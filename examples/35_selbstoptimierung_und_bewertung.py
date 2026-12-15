"""
Beispiel 35 – Selbstoptimierung, Trainingsarten, Bewertungsarten, Umsetzung
===========================================================================

* Regler (training.autopilot) passen Lernrate, Clipping und Regularisierung während des Trainings an –
  jede Änderung steht mit Grund im Ergebnis, die Konfiguration bleibt unverändert
* Trainingsarten (training.procedure): mehrfach, fortschreitend, feinabstimmung
* Bewertungsarten (evaluation / projekt.assess): Testmenge mit Bootstrap-Intervallen, Kreuzvalidierung, Berichte
* Umsetzung (execution): exportiert und quantisiert – geprüft gegen die direkte Ausführung
* Vorab-Prüfung: Feinabstimmung ohne Quelle meldet KB-310, bevor etwas gebaut wird

Ausführen:  python examples/35_selbstoptimierung_und_bewertung.py
"""

import tempfile
import warnings

from ki_baukasten import IncompatibleSettingsError, Project
from ki_baukasten.training.data_utils import as_tensor_dict

warnings.simplefilter("ignore")
LEISE = {"training.verbose": False, "deployment.show_after_training": False, "training.callbacks": [],
         "training.logging.backends": []}


def projekt(schritte: int, **einstellungen) -> Project:
    p = Project.from_preset("tabellen_klassifikation")
    for pfad, wert in {**LEISE, "training.max_steps": schritte, **einstellungen}.items():
        p.set(pfad, wert)
    return p


# --- 1. Selbstoptimierung --------------------------------------------------------------------------------
p = projekt(200, **{"training.eval_every_steps": 20, "training.test_split": 0.2})
p.enable("autopilot")                       # empfohlene Regler: lr_plateau, auto_clip, nan_backoff, regularization_adapt
print("Regler:", [s.name for s in p.config.training.autopilot.controllers])
ergebnis = p.train()
print("\n" + ergebnis.summary())
for a in ergebnis.adjustments[:4]:
    print(f"  Schritt {a['step']:>3}  {a['controller']:<22} {a['setting']}: {a['old']:.4g} → {a['new']:.4g}  ({a['reason']})")

# --- 2. Bewertungsarten ----------------------------------------------------------------------------------
bewertung = p.assess(reports=["basis", "kalibrierung", "groesse", "latenz"], bootstrap_samples=300)
print("\n" + bewertung.summary())
kv = projekt(60).assess("kreuzvalidierung", folds=3, steps_per_fold=60, metrics=["accuracy"])
print("\n" + kv.summary())

# --- 3. Umsetzung ----------------------------------------------------------------------------------------
x = as_tensor_dict(p.data().train)["inputs"][:256]
direkt = p.predict(x)
for umsetzung in ("exportiert", "quantisiert"):
    p.set("execution.backend", umsetzung)                  # das trainierte Modell bleibt erhalten
    abweichung = float((p.predict(x) - direkt).abs().max())
    print(f"Umsetzung {umsetzung:<11} größte Abweichung zur direkten Ausführung: {abweichung:.2e}")
p.set("execution.backend", "eager")

# --- 4. Trainingsarten -----------------------------------------------------------------------------------
mehrfach = projekt(80, **{"training.procedure": {"name": "mehrfach", "args": {"runs": 3}}}).train()
print("\nmehrfach:", [round(lauf["wert"], 4) for lauf in mehrfach.procedure["laeufe"]],
      "→ behalten: Lauf", mehrfach.procedure["gewaehlt"])

wachsen = projekt(150, **{"training.procedure": {"name": "fortschreitend", "args": {"stages": 3}}}).train()
print("fortschreitend:", [stufe["parameter"] for stufe in wachsen.procedure["stufen"]], "Parameter je Stufe")

with tempfile.TemporaryDirectory() as ordner:
    p.save(ordner)
    fein = projekt(60, **{"training.procedure": {"name": "feinabstimmung",
                                                 "args": {"source": ordner, "freeze": "rumpf"}}}).train()
    print("feinabstimmung:", {k: fein.procedure[k] for k in ("lernrate", "eingefroren", "modus")})

# --- 5. Vorab-Prüfung ------------------------------------------------------------------------------------
try:
    projekt(10, **{"training.procedure": "feinabstimmung"}).train()
except IncompatibleSettingsError as exc:
    print(f"\nVorab erkannt: {exc.code} bei {exc.paths} – gebaut wurde nichts")
