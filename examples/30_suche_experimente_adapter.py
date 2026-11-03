"""
Beispiel 30 – Intelligente Suche, Experiment-Datenbank, Ereignisse und Adapter-Verwaltung
=========================================================================================

* ``tune("tpe" | "cmaes" | "asha" | "hyperband" | "nsga2" | "island" | "map_elites")``: zusätzlich zu Zufall, Gitter,
  Evolution, Schwarm und PBT. Jede Suche kann ein **Journal** führen: nach einem Abbruch läuft sie ohne
  Neuberechnung weiter.
* Logger-Ziel ``sqlite``: jeder Trainingslauf mit Konfiguration, Kennzahlen und Daten-Fingerabdruck – vergleichbar.
* Ereignisbus: ``p.events.subscribe("suche.*", …)`` für eigene Oberflächen, Protokolle und Benachrichtigungen.
* LoRA-Varianten (rsLoRA, LoRA+, VeRA) und mehrere **benannte Adapter** für ein Basismodell.

Ausführen:  python examples/30_suche_experimente_adapter.py
"""

import tempfile
import warnings
from pathlib import Path

import torch
from torch import nn

from ki_baukasten import Project
from ki_baukasten.memory.adapters import AdapterManager
from ki_baukasten.memory.lora import LoRAConfig, apply_lora, lora_parameter_count

warnings.simplefilter("ignore")
LEISE = {"training.verbose": False, "deployment.show_after_training": False, "training.callbacks": []}
ordner = Path(tempfile.mkdtemp(prefix="ki_beispiel30_"))

# --- 1. TPE-Suche mit Journal und Ereignissen ---------------------------------------------------
print("1) TPE-Suche – Ereignisse mitlesen, Journal schreiben")
p = Project.from_preset("tabellen_klassifikation", **LEISE)
p.events.subscribe("suche.versuch", lambda e: print(f"   Ereignis: Versuch {e['nr']} → Wert {e['score']:.4f}"
                                                    f"{' (aus Journal)' if e['aus_journal'] else ''}"))
RAUM = {"training.optimizer.lr": {"min": 1e-3, "max": 3e-2, "log": True},
        "training.optimizer.weight_decay": [0.0, 0.01, 0.1]}
journal = ordner / "suche.jsonl"
ergebnis = p.tune("tpe", space=RAUM, trials=6, steps_per_trial=15, journal=str(journal), apply_best=False)
print(ergebnis)

print("\n   Zweiter Aufruf mit demselben Journal – nichts wird neu gerechnet:")
q = Project.from_preset("tabellen_klassifikation", **LEISE)
q.events.subscribe("suche.versuch", lambda e: print(f"   Ereignis: Versuch {e['nr']} aus Journal: {e['aus_journal']}"))
wieder = q.tune("tpe", space=RAUM, trials=6, steps_per_trial=15, journal=str(journal), apply_best=False)
print(f"   gleiche Parameter wie zuvor: {[t.params for t in wieder.trials] == [t.params for t in ergebnis.trials]}")

# --- 2. Experiment-Datenbank (SQLite) ------------------------------------------------------------
print("\n2) Experiment-Datenbank – zwei Läufe aufzeichnen und vergleichen")
db = ordner / "experimente.db"
for lr in (3e-3, 3e-2):
    e = Project.from_preset("tabellen_klassifikation", **LEISE, **{
        "training.max_steps": 30, "training.optimizer.lr": lr,
        "training.logging.backends": [{"name": "sqlite", "args": {"path": str(db), "tags": ["demo"],
                                                                  "note": f"Lernrate {lr}"}}]})
    e.train()
speicher = e.experiments(db)
laeufe = speicher.runs()
print(speicher.compare(laeufe))
beste = speicher.best("val_loss", mode="min")
print(f"   bester Lauf nach val_loss: {beste.name} – {beste.note}")

# --- 3. LoRA-Varianten ---------------------------------------------------------------------------
print("\n3) LoRA-Varianten im Vergleich der trainierbaren Parameter")


def netz() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 8))


for titel, optionen in (("LoRA", {}), ("rsLoRA (α/√r)", {"rslora": True}), ("VeRA (nur zwei Vektoren je Schicht)", {"vera": True})):
    m = netz()
    apply_lora(m, LoRAConfig.from_dict(dict(enabled=True, rank=16, alpha=16.0, targets=".*", **optionen)))
    print(f"   {titel:<38} trainierbar: {lora_parameter_count(m)[0]:>6}")

# --- 4. Mehrere benannte Adapter für ein Basismodell ---------------------------------------------
print("\n4) Adapter-Verwaltung – zwei Adapter, umschalten, mischen, verschmelzen")
modell = netz()
x = torch.randn(4, 32)
basis = modell(x).detach()
am = AdapterManager(modell, LoRAConfig.from_dict(dict(rank=4, alpha=8.0, targets=".*", exclude=None, train_also=None)))
for name, start in (("deutsch", 1), ("recht", 2)):
    am.add(name)
    torch.manual_seed(start)                       # „trainieren“: hier einfach zufällig verändern
    for w in modell.parameters():
        if w.requires_grad:
            with torch.no_grad():
                w.copy_(torch.randn_like(w) * 0.1)
am.activate("deutsch")
a = modell(x).detach()
am.activate("recht")
b = modell(x).detach()
with am.disabled():
    ohne = modell(x).detach()
print(f"   Adapter: {am.names()}; Basismodell unverändert: {torch.allclose(ohne, basis, atol=1e-6)}; "
      f"die Adapter wirken unterschiedlich: {not torch.allclose(a, b)}")
am.combine(["deutsch", "recht"], [0.5, 0.5], "mix")
print(f"   Mischung 'mix' angelegt; Größe der Änderung: {am.delta_norm('mix'):.3f}")
am.save("mix", ordner / "mix.pt")
print(f"   gespeichert: {(ordner / 'mix.pt').name}; endgültig einrechnen: {am.merge('mix')} Schichten")
print(f"\nAlles lag in: {ordner}")
