"""
Beispiel 33 – Bis zum einzelnen Neuron, Neues per Formel, verständliche Fehler
==============================================================================

* Formel-Bausteine: eigene Aktivierung (mit lernbarer Konstante je Neuron), eigener Verlust, eigener Lernraten-
  Verlauf und eine eigene Kennzahl – ohne eine Zeile Python-Code, sicher ausgewertet (kein eval)
* Eingriffe je Neuron: einzelne Neuronen ausschalten, ein Neuron des Kopfes festhalten (Lernrate 0 nur für diese Zeile)
* Verständliche Fehler: eine unpassende Zusammenstellung wird vorab mit Code und Einstellung erklärt
  (Unbekanntes erklärt die Erstschritt-Diagnose) statt mit einer kryptischen torch-Meldung
* Erweiterungen: welche Erweiterungspakete installiert/geladen sind

Ausführen:  python examples/33_neuronen_formeln_erweiterungen.py
"""

import warnings

import torch
from torch import nn

from ki_baukasten import Project
from ki_baukasten.core import CompositionError
from ki_baukasten.core.plugins import plugin_report

warnings.simplefilter("ignore")
LEISE = {"training.verbose": False, "deployment.show_after_training": False, "training.callbacks": [],
         "training.logging.backends": [], "training.max_steps": 60}

# --- 1. Neues per Formel ------------------------------------------------------------------------------
p = Project.from_preset("tabellen_klassifikation", **LEISE, **{
    "model.hidden_dims": [64, 64],                                                  # alle Schichten 64 breit
    "model.layer.activation": {"name": "formel", "expression": "x * sigmoid(a * x)", "learnable": "a=1.0",
                               "per_neuron": 64},                                   # jedes Neuron: eigenes a
    "training.losses": [{"name": "formel", "expression": "-(1 - prob) ** 2 * logp"}],   # Focal Loss
    "training.scheduler": {"name": "formel", "expression": "min(1, (step + 1) / 10) * (1 - 0.9 * progress)"},
    "training.metrics": ["accuracy", {"name": "formel", "expression": "1 - mean(correct)", "label": "fehlerrate"}],
    # --- 2. je Neuron: die ersten 8 Neuronen der ersten Schicht ausschalten, Neuron 0 des Kopfes festhalten
    "module_rules": [{"module_type": "Linear", "scope": "nur_einer", "pick": "0",
                      "op": {"name": "ablate", "neurons": "0:8"}}],
    "tensor_rules": [{"module_type": "Linear", "param_kind": "weight", "scope": "nur_einer", "pick": "-1",
                      "index": "0, :", "op": {"name": "lr_scale", "factor": 0.0}}],
})
head_before = [m for m in p._ensure_model().modules() if isinstance(m, nn.Linear)][-1].weight.detach().clone()
history = [r for r in p.train() if "loss" in r]
print(f"Focal-Verlust (Formel): {history[0]['loss']:.3f} → {history[-1]['loss']:.3f}")
print("Kennzahlen:", {k: round(v, 3) for k, v in p.history[-1].items() if k.startswith("val_")})
act = next(m for m in p.model.modules() if type(m).__name__ == "FormulaActivation")
a = act.consts["a"].detach()
print(f"Lernbare Konstante a je Neuron: min {a.min():.3f}, max {a.max():.3f} (Start 1.0)")
head = [m for m in p.model.modules() if isinstance(m, nn.Linear)][-1].weight.detach()
print("Neuron 0 des Kopfes unverändert:", torch.equal(head[0], head_before[0]),
      "| Neuron 1 hat gelernt:", not torch.equal(head[1], head_before[1]))
first = [m for m in p.model.modules() if isinstance(m, nn.Linear)][0]
x = p.data().train["inputs"][:4]
print("Ausgeschaltete Neuronen 0–7 liefern 0:", bool((first(x)[:, :8] == 0).all()))

# --- 3. Verständliche Fehler ----------------------------------------------------------------------------
falsch = Project.from_preset("tabellen_klassifikation", **LEISE, **{"training.paradigm": "masked_lm"})
try:
    falsch.train()
except CompositionError as exc:          # seit 1.9 schon vor dem Bauen erkannt (IncompatibleSettingsError, Code KB-201)
    print(f"\nVerständlicher Fehler ({exc.code}, betrifft {exc.paths}):\n" + str(exc))

# --- 4. Erweiterungen -----------------------------------------------------------------------------------
print("\n" + plugin_report())
