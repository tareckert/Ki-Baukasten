"""
ki_baukasten.analysis.assess
============================

**Bewertungsarten** (``project.evaluation``, ``Project.assess``) – *wie* die Qualität eines Modells gemessen wird,
mit Streuung und Konfidenzintervall statt einer einzelnen Zahl::

    bericht = projekt.assess()                                   # Methode aus evaluation.method
    bericht = projekt.assess("kreuzvalidierung", folds=5)
    bericht = projekt.assess("bootstrap", reports=["basis", "kalibrierung", "latenz"])
    print(bericht.summary())
    bericht.metrics["val_accuracy"], bericht.ci["val_accuracy"]

====================  ==================================================================================
Methode               Was gemessen wird
====================  ==================================================================================
``auto``              Testmenge, falls vorhanden, sonst Validierung – mit Bootstrap-Intervallen
``validierung``       einmal auf der Validierungsmenge (schnell; durch Auswahl/Early Stopping leicht geschönt)
``test``              einmal auf der zurückgehaltenen Testmenge (ehrlich)
``bootstrap``         Test-/Validierungsmenge + Konfidenzintervalle durch Ziehen mit Zurücklegen (kein
                      Neutraining)
``kreuzvalidierung``  k-fach: k Modelle, Mittel ± Streuung, Intervall nach Nadeau & Bengio korrigiert
``stratifiziert``     k-fach mit gleichen Klassenanteilen je Teil
``wiederholt``        k-fach mehrmals mit anderen Seeds (stabilste Schätzung)
``gruppen``           k-fach, jede Gruppe (Datenfeld ``groups``) ganz in einem Teil – kein Leck zwischen Gruppen
``zeitreihe``         vorwärts gerichtet (walk-forward): trainiert wird nur auf früheren Blöcken
====================  ==================================================================================

Zusatzberichte (``evaluation.reports``): ``basis`` (gegen triviale Vorhersage) · ``kalibrierung`` (ECE, Brier) ·
``robustheit`` (Rauschen, FGSM/PGD) · ``fehleranalyse`` · ``merkmalswichtigkeit`` · ``latenz`` · ``groesse`` ·
``fairness`` (Datenfeld ``groups``).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from ..core import BaseConfig, ConfigError, Level, Param, T

METHODS = {
    "auto": "Testmenge, falls vorhanden – sonst Validierung; mit Bootstrap-Konfidenzintervallen",
    "validierung": "einmal auf der Validierungsmenge (schnell, durch Auswahl leicht geschönt)",
    "test": "einmal auf der zurückgehaltenen Testmenge (ehrlich)",
    "bootstrap": "Konfidenzintervalle durch Ziehen mit Zurücklegen auf Test-/Validierungsmenge (kein Neutraining)",
    "kreuzvalidierung": "k-fache Kreuzvalidierung (Aufteilung nach training.validation_strategy)",
    "stratifiziert": "k-fache Kreuzvalidierung mit gleichen Klassenanteilen je Teil",
    "wiederholt": "k-fache Kreuzvalidierung mehrmals mit verschiedenen Seeds",
    "gruppen": "gruppierte Kreuzvalidierung (Datenfeld 'groups' bleibt zusammen)",
    "zeitreihe": "vorwärts gerichtete Validierung (walk-forward) für Zeitreihen",
}
_CV = {"kreuzvalidierung": "auto", "stratifiziert": "stratifiziert", "wiederholt": "auto", "gruppen": "gruppe",
       "zeitreihe": "zeitlich"}
REPORTS = {
    "basis": "Vergleich mit trivialer Vorhersage (häufigste Klasse / Mittelwert)",
    "kalibrierung": "Kalibrierung der Wahrscheinlichkeiten (ECE, Brier)",
    "robustheit": "Qualität unter Rauschen und gezielten Störungen (FGSM/PGD)",
    "fehleranalyse": "größte Fehler und häufigste Verwechslungen",
    "merkmalswichtigkeit": "Permutations-Wichtigkeit der Eingabemerkmale (Tabellen)",
    "latenz": "Vorhersagezeit je Batch und je Beispiel",
    "groesse": "Parameter und Speicherbedarf des Modells",
    "fairness": "Kennzahlen je Gruppe (Datenfeld 'groups')",
}


class EvaluationConfig(BaseConfig):
    __title__ = "Bewertung"
    __tooltip__ = T(
        "Wie die Qualität gemessen wird (Project.assess, Ablauf-Stufe 'bewertung').",
        "Eine einzelne Zahl täuscht; Streuung und Konfidenzintervall zeigen, wie sicher das Ergebnis ist.",
        "Vor jeder Entscheidung zwischen Modellen.",
    )
    method = Param("auto", choices=METHODS, tooltip=T(
        "Bewertungsart.", "Bestimmt, auf welchen Daten und wie oft gemessen wird.",
        "auto; kleine Datensätze: kreuzvalidierung/wiederholt; Zeitreihen: zeitreihe."))
    folds = Param(5, min=2, max=100, active_if="_.method in ('kreuzvalidierung', 'stratifiziert', 'wiederholt', "
                                               "'gruppen', 'zeitreihe')", tooltip=T(
        "Anzahl Teile (k) der Kreuzvalidierung.", "Mehr Teile = mehr Trainingsdaten je Modell, mehr Rechenzeit.",
        "5; sehr kleine Daten: 10."))
    repeats = Param(3, min=1, max=50, active_if="_.method == 'wiederholt'", tooltip=T(
        "Wiederholungen mit anderen Seeds.", "Glättet den Zufall der Aufteilung.", "3–5."))
    bootstrap_samples = Param(500, min=50, max=100000, active_if="_.method in ('auto', 'bootstrap')", tooltip=T(
        "Anzahl Ziehungen für die Bootstrap-Intervalle.", "Mehr = stabilere Intervallgrenzen, mehr Rechenzeit.",
        "500; für Veröffentlichungen 2000."))
    confidence = Param(0.95, min=0.5, max=0.999, tooltip=T(
        "Konfidenzniveau der Intervalle.", "0.95 = in 95 % der Fälle liegt der wahre Wert im Intervall.", "0.95."))
    steps_per_fold = Param(None, type=int, min=1, nullable=True, level=Level.ADVANCED, tooltip=T(
        "Trainingsschritte je Teilmodell (None = wie training.max_steps/epochs).", "Kreuzvalidierung billiger "
        "machen.", "None."))
    metrics = Param([], item_type=str, tooltip=T(
        "Nur diese Kennzahlen berichten (leer = alle; mit oder ohne Präfix val_/test_).",
        "Übersichtlicher Bericht.", "leer."))
    primary = Param(None, type=str, nullable=True, tooltip=T(
        "Hauptkennzahl des Berichts (None = Verlust bzw. erste Kennzahl).", "Für Vergleiche und Ranglisten.",
        "z. B. accuracy, f1, rmse."))
    reports = Param([], item_type=str, tooltip=T(
        "Zusatzberichte: basis, kalibrierung, robustheit, fehleranalyse, merkmalswichtigkeit, latenz, groesse, "
        "fairness.", "Mehr als eine Kennzahl: Basisvergleich, Kalibrierung, Robustheit …", "basis, kalibrierung."))
    seed = Param(0, min=0, level=Level.ADVANCED, tooltip=T(
        "Zufalls-Seed für Aufteilungen und Bootstrap.", "Reproduzierbare Berichte.", "0."))


@dataclass
class Assessment:
    """Ergebnis von ``Project.assess``: Mittel/Punktwerte, Streuung, Konfidenzintervalle, Werte je Teil, Berichte."""

    method: str
    data: str                                       # test · validierung · kreuzvalidierung …
    metrics: dict[str, float]
    std: dict[str, float] = field(default_factory=dict)
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    confidence: float = 0.95
    folds: list[dict[str, float]] = field(default_factory=list)
    n: int | None = None
    primary: str | None = None
    reports: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    seconds: float = 0.0

    def __getitem__(self, key: str) -> float:
        return self.metrics[key]

    @property
    def value(self) -> float | None:
        """Wert der Hauptkennzahl."""
        return self.metrics.get(self.primary) if self.primary else None

    def as_dict(self) -> dict[str, Any]:
        def plain(v: Any) -> Any:
            if hasattr(v, "as_dict"):
                return v.as_dict()
            if isinstance(v, dict):
                return {str(k): plain(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [plain(x) for x in v]
            if isinstance(v, (int, float, str, bool)) or v is None:
                return v
            if isinstance(v, torch.Tensor):
                return v.tolist()
            return str(v)

        return {"method": self.method, "data": self.data, "metrics": self.metrics, "std": self.std,
                "ci": {k: list(v) for k, v in self.ci.items()}, "confidence": self.confidence, "folds": self.folds,
                "n": self.n, "primary": self.primary, "value": self.value, "reports": plain(self.reports),
                "notes": list(self.notes), "seconds": self.seconds}

    def summary(self) -> str:
        head = f"Bewertung '{self.method}' ({self.data}"
        head += f", {self.n} {'Teile' if self.folds else 'Beispiele'}" if self.n else ""
        head += f", {self.seconds:.1f} s)"
        lines = [head]
        for k, v in self.metrics.items():
            mark = "★ " if k == self.primary else "  "
            text = f"  {mark}{k} = {v:.4g}"
            if k in self.std and self.std[k] == self.std[k]:
                text += f" ± {self.std[k]:.2g}"
            if k in self.ci:
                lo, hi = self.ci[k]
                text += f"   [{lo:.4g}, {hi:.4g}] ({self.confidence:.0%})"
            lines.append(text)
        for name, rep in self.reports.items():
            body = str(rep) if not isinstance(rep, dict) else ", ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in list(rep.items())[:8])
            lines.append(f"  {REPORTS.get(name, name)}:")
            lines.extend("    " + line for line in body.splitlines()[:12])
        lines.extend(f"  Hinweis: {n}" for n in self.notes)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


# ===========================================================================
# Ablauf
# ===========================================================================

def _keep(metrics: dict[str, float], wanted: list[str]) -> dict[str, float]:
    if not wanted:
        return dict(metrics)
    base = {w.split("_", 1)[1] if w.startswith(("val_", "test_")) else w for w in wanted}
    return {k: v for k, v in metrics.items() if k in wanted or k.split("_", 1)[-1] in base}


def _primary(metrics: dict[str, float], wanted: str | None, notes: list[str],
             with_interval: Any = None) -> str | None:
    """Hauptkennzahl: die gewünschte, sonst der Verlust – bei Bewertungen mit Intervallen bevorzugt eine Kennzahl,
    die ein Intervall hat (Bootstrap zieht aus den Vorhersagen; den Verlust kann es nicht neu berechnen)."""
    if wanted:
        for k in metrics:
            if k == wanted or k.split("_", 1)[-1] == wanted:
                return k
        notes.append(f"Hauptkennzahl '{wanted}' nicht im Bericht – gewählt wird automatisch.")
    pool = [k for k in metrics if not with_interval or k in with_interval] or list(metrics)
    for k in pool:
        if k.endswith("_loss") or k == "loss":
            return k
    return next(iter(pool), None)


def _take(pred: Any, idx: torch.Tensor) -> Any:
    from ..training.metrics import SeqPred

    if isinstance(pred, SeqPred):
        return SeqPred(pred.ids[idx], pred.nll[idx])
    return pred[idx]


def bootstrap(collector: Any, specs: list, samples: int, confidence: float, seed: int,
              prefix: str) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    """Perzentil-Intervalle und Streuung aller Kennzahlen durch Ziehen mit Zurücklegen aus den Vorhersagen."""
    from ..training.metrics import auto_specs, compute_metrics
    from .stats import mean_std, percentile

    res = collector.result() if collector is not None else None
    if res is None:
        return {}, {}
    pred, target = res
    n = target.shape[0]
    if n < 2:
        return {}, {}
    chosen = list(specs) or auto_specs(collector.task or "regression")
    gen = torch.Generator().manual_seed(seed)
    values: dict[str, list[float]] = {}
    for _ in range(samples):
        idx = torch.randint(0, n, (n,), generator=gen)
        for k, v in compute_metrics(chosen, _take(pred, idx), target[idx], prefix=prefix).items():
            if math.isfinite(v):
                values.setdefault(k, []).append(v)
    alpha = (1 - confidence) / 2 * 100
    ci = {k: (percentile(v, alpha), percentile(v, 100 - alpha)) for k, v in values.items() if len(v) > 1}
    std = {k: mean_std(v)[1] for k, v in values.items() if len(v) > 1}
    return ci, std


def _point(project: Any, method: str, e: EvaluationConfig, notes: list[str]) -> tuple[Assessment, Any]:
    trainer = project._eval_trainer()
    use_test = method == "test" or (method in ("auto", "bootstrap") and project.test_data is not None)
    if use_test:
        if project.test_data is None:
            raise ConfigError("Keine Testmenge vorhanden – training.test_split > 0 setzen und neu trainieren, oder "
                              "evaluation.method = 'validierung'/'bootstrap'.", "evaluation.method")
        data, which, prefix = project.test_data, "test", "test_"
    else:
        bundle = project.data()
        data = trainer.val_data if trainer.val_data is not None else (bundle.val if bundle.val is not None
                                                                       else bundle.train)
        which, prefix = "validierung", "val_"
        if bundle.val is None and trainer.val_data is None:
            notes.append("Keine Validierungsmenge – gemessen wurde auf den Trainingsdaten (geschönt).")
    metrics = trainer.evaluate(data, prefix=prefix)
    ci: dict[str, tuple[float, float]] = {}
    std: dict[str, float] = {}
    collector = getattr(trainer, "last_collector", None)
    if method in ("auto", "bootstrap"):
        ci, std = bootstrap(collector, list(trainer.cfg.metrics), e.bootstrap_samples, e.confidence, e.seed, prefix)
        if not ci:
            notes.append("Für Bootstrap-Intervalle fehlen gesammelte Vorhersagen (Metriken aus/zu wenige Beispiele).")
    n = getattr(collector, "n", None) or None
    return Assessment(method, which, metrics, std, ci, e.confidence, n=n, notes=notes), data


def _cross(project: Any, method: str, e: EvaluationConfig, notes: list[str]) -> Assessment:
    from .stats import mean_std, t_interval

    repeats = e.repeats if method == "wiederholt" else 1
    folds: list[dict[str, float]] = []
    for r in range(repeats):
        out = project.cross_validate(e.folds, e.steps_per_fold, seed=e.seed + r, strategy=_CV[method])
        folds.extend(out["folds"])
    keys = [k for k in folds[0] if all(k in f for f in folds)]
    mean, std, ci = {}, {}, {}
    # Überlappende Trainingsmengen: Varianz-Korrektur nach Nadeau & Bengio (n_test/n_train = 1/(k-1)); bei
    # vorwärts gerichteter Validierung sind die Teile nicht austauschbar → einfaches t-Intervall.
    extra = 0.0 if method == "zeitreihe" else 1.0 / (e.folds - 1)
    for k in keys:
        vals = [float(f[k]) for f in folds]
        mean[k], std[k] = mean_std(vals)
        ci[k] = t_interval(vals, e.confidence, extra)
    return Assessment(method, f"{e.folds}-fach" + (f" × {repeats}" if repeats > 1 else ""), mean, std, ci,
                      e.confidence, folds=folds, n=len(folds), notes=notes)


def _tensors(data: Any) -> dict | None:
    """Daten als dict von Tensoren (Datensatz-Objekte, Teilmengen …) – None, wenn nicht möglich."""
    if isinstance(data, dict):
        return data
    try:
        from ..training.data_utils import as_tensor_dict

        out = as_tensor_dict(data)
    except Exception:  # noqa: BLE001 - z. B. Datenströme ohne Länge
        return None
    return out if isinstance(out, dict) else None


def _report(project: Any, name: str, data: Any, assessment: Assessment) -> Any:
    if name == "basis":
        return project.baseline(data)
    if name == "kalibrierung":
        from ..training.metrics import compute_metrics
        from ..core import ComponentSpec

        collector = getattr(project.trainer, "last_collector", None)
        res = collector.result() if collector is not None else None
        if res is None or collector.task != "klassifikation":
            raise ConfigError("nur für Klassifikation mit gesammelten Vorhersagen")
        specs = [ComponentSpec.from_value("metric", m) for m in ("ece", "brier", "log_loss")]
        return compute_metrics(specs, *res, prefix="")
    if name == "robustheit":
        return project.robustness_report(data)
    if name == "fehleranalyse":
        return project.error_analysis(data)
    if name == "merkmalswichtigkeit":
        return project.feature_importance(data)
    if name == "fairness":
        tensors = _tensors(data)
        groups = tensors.get("groups") if tensors else None
        if groups is None:
            col = project.config.workflow.fairness_column
            if not col:
                raise ConfigError("braucht das Datenfeld 'groups' oder workflow.fairness_column")
            groups = col
        return project.fairness_report(groups, data)
    if name == "groesse":
        model = project._ensure_model()
        params = sum(p.numel() for p in model.parameters())
        nbytes = sum(p.numel() * p.element_size() for p in model.parameters()) + \
            sum(b.numel() * b.element_size() for b in model.buffers())
        return {"parameter": params, "trainierbar": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "megabyte": round(nbytes / 2 ** 20, 3)}
    if name == "latenz":
        tensors = _tensors(data)
        x = tensors.get("inputs") if tensors else None
        if not isinstance(x, torch.Tensor) or len(x) == 0:
            raise ConfigError("braucht Eingaben als Tensor")
        batch = x[: min(len(x), project.config.training.eval_batch_size or project.config.training.batch_size)]
        project.predict(batch)                       # Aufwärmen (Kompilierung, Caches)
        runs, start = 5, time.perf_counter()
        for _ in range(runs):
            project.predict(batch)
        ms = (time.perf_counter() - start) / runs * 1000
        return {"ms_je_batch": round(ms, 4), "ms_je_beispiel": round(ms / len(batch), 5), "batchgroesse": len(batch),
                "umsetzung": project.config.execution.backend}
    raise ConfigError(f"Unbekannter Bericht '{name}'. Erlaubt: {', '.join(REPORTS)}.", "evaluation.reports")


def run_assessment(project: Any, e: EvaluationConfig) -> Assessment:
    """Führt die Bewertung nach ``e`` aus (siehe Modul-Doku)."""
    start = time.time()
    unknown = [r for r in e.reports if r not in REPORTS]
    if unknown:
        raise ConfigError(f"Unbekannte Berichte {unknown}. Erlaubt: {', '.join(REPORTS)}.", "evaluation.reports")
    notes: list[str] = []
    method = e.method
    data = None
    if method in _CV:
        result = _cross(project, method, e, notes)
        if project.model is not None and project.trainer is not None:
            data = project.test_data if project.test_data is not None else project.trainer.val_data
    else:
        result, data = _point(project, method, e, notes)
    result.metrics = _keep(result.metrics, list(e.metrics))
    result.std = {k: v for k, v in result.std.items() if k in result.metrics}
    result.ci = {k: v for k, v in result.ci.items() if k in result.metrics}
    result.primary = _primary(result.metrics, e.primary, notes, result.ci)
    for name in e.reports:
        if data is None:
            notes.append(f"{name}: übersprungen (kein trainiertes Modell im Projekt – erst trainieren).")
            continue
        try:
            result.reports[name] = _report(project, name, data, result)
        except (ConfigError, ValueError, RuntimeError) as exc:
            notes.append(f"{name}: übersprungen ({str(exc).splitlines()[0]})")
    result.seconds = time.time() - start
    return result


__all__ = ["Assessment", "EvaluationConfig", "METHODS", "REPORTS", "bootstrap", "run_assessment"]
