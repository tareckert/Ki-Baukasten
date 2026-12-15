"""
ki_baukasten.workflow.search
============================

**Automatische Suche** nach guten Einstellungen – von Zufall bis Schwarmintelligenz.

=============  =====================================================================================
Verfahren      Idee
=============  =====================================================================================
``random``     zufällige Punkte im Suchraum (Bergstra & Bengio 2012: oft besser als Gitter)
``grid``       alle Kombinationen weniger Werte je Einstellung
``evolution``  genetischer Algorithmus: die Besten überleben, werden gekreuzt und mutiert
``pso``        Partikelschwarm: jedes Partikel fliegt zu seinem und dem besten Punkt des Schwarms
``pbt``        Population Based Training: alle trainieren gleichzeitig; Schlechte kopieren Gewichte, Optimierer-
               und EMA-Zustand und Einstellungen der Guten und verändern sie leicht – die Einstellungen ändern
               sich *während* des Trainings (nur Trainings-Einstellungen, keine Architektur)
``tpe`` …      ``tpe``, ``cmaes``, ``asha``, ``hyperband``, ``nsga2``, ``island``, ``map_elites`` – siehe
               :mod:`ki_baukasten.workflow.search_extra`
=============  =====================================================================================

Jede Dimension wird intern auf ``[0, 1]`` abgebildet (Zahlenbereiche linear oder logarithmisch,
Auswahllisten über den Index) – so arbeiten Evolution und Schwarm mit beliebigen Einstellungen.
"""

from __future__ import annotations

import copy
import itertools
import math
import random
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

from ..core import ConfigError, format_number


# ===========================================================================
# Suchraum
# ===========================================================================

@dataclass
class Dim:
    path: str
    choices: list | None = None
    low: float = 0.0
    high: float = 1.0
    log: bool = False
    integer: bool = False

    def value(self, u: float) -> Any:
        u = min(1.0, max(0.0, u))
        if self.choices is not None:
            return copy.deepcopy(self.choices[min(len(self.choices) - 1, int(u * len(self.choices)))])
        if self.log:
            v = math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low)))
        else:
            v = self.low + u * (self.high - self.low)
        return int(round(v)) if self.integer else float(f"{v:.4g}")

    def unit(self, value: Any) -> float:
        """Umkehrung von ``value`` (für Startpunkte aus der aktuellen Konfiguration)."""
        if self.choices is not None:
            idx = self.choices.index(value) if value in self.choices else 0
            return (idx + 0.5) / len(self.choices)
        v = float(value)
        if self.log:
            return (math.log(max(v, 1e-30)) - math.log(self.low)) / (math.log(self.high) - math.log(self.low))
        return (v - self.low) / (self.high - self.low) if self.high > self.low else 0.5

    def grid(self, n: int = 3) -> list[Any]:
        if self.choices is not None:
            return [copy.deepcopy(c) for c in self.choices]
        return list(dict.fromkeys(self.value(i / (n - 1)) for i in range(n)))


def parse_space(space: dict[str, Any]) -> list[Dim]:
    dims = []
    for path, spec in space.items():
        if isinstance(spec, (list, tuple)):
            dims.append(Dim(path, choices=list(spec)))
        elif isinstance(spec, dict) and "min" in spec and "max" in spec:
            low, high = float(spec["min"]), float(spec["max"])
            if spec.get("log") and low <= 0:
                raise ConfigError(f"Suchraum '{path}': log-Bereich braucht min > 0.", "workflow.search.space")
            dims.append(Dim(path, low=low, high=high, log=bool(spec.get("log")),
                            integer=spec.get("type") == "int"))
        else:
            raise ConfigError(f"Suchraum '{path}': erwartet Liste von Werten oder {{'min', 'max'}}.",
                              "workflow.search.space")
    return dims


_AUTO_LEVELS = {"standard": ("basic", False), "erweitert": ("advanced", False), "experte": ("expert", False),
                "komponenten": ("advanced", True)}


def space_options(settings: Any) -> dict[str, Any]:
    """Die Suchraum-Einstellungen ``workflow.search.space_*`` als Argumente für ``auto_space``."""
    from .space import DEFAULT_INCLUDE

    def get(name: str, default: Any) -> Any:
        value = getattr(settings, name, None) if settings is not None else None
        return default if value is None else value

    return {"include": tuple(get("space_include", ()) or DEFAULT_INCLUDE), "exclude": tuple(get("space_exclude", ())),
            "max_dims": getattr(settings, "space_max_dims", None) if settings is not None else None,
            "range_factor": float(get("space_range_factor", 10.0)), "unit_factor": float(get("space_unit_factor", 3.0)),
            "int_factor": float(get("space_int_factor", 2.0)), "max_choices": int(get("space_max_choices", 12))}


def search_space_for(project: Any, mode: str = "standard", settings: Any = None) -> dict[str, Any]:
    """Suchraum für ``workflow.search.auto_space`` (wenn ``space`` leer ist); ``settings`` = die Such-Einstellungen
    (Standard: ``project.config.workflow.search``) mit Bereichen und Faktoren ``space_*``."""
    if mode == "basis":
        return default_space(project)
    from .space import auto_space

    if settings is None:
        settings = getattr(getattr(getattr(project, "config", None), "workflow", None), "search", None)
    level, components = _AUTO_LEVELS.get(mode, ("basic", False))
    space = auto_space(project, level=level, components=components, **space_options(settings))
    return space or default_space(project)


def default_space(project: Any) -> dict[str, Any]:
    """Kleiner fester Suchraum (``auto_space = 'basis'``): Lernrate, Weight-Decay, Dropout, Batchgröße."""
    cfg = project.config
    space: dict[str, Any] = {}
    try:
        lr = float(cfg.get("training.optimizer.lr"))
        space["training.optimizer.lr"] = {"min": lr / 10, "max": min(1.0, lr * 10), "log": True}
    except Exception:  # noqa: BLE001
        pass
    if cfg.find("training.optimizer.weight_decay"):
        space["training.optimizer.weight_decay"] = [0.0, 0.01, 0.1]
    drop = [p for p in cfg.find("model.**.dropout")]
    if drop:
        space[drop[0]] = [0.0, 0.1, 0.2]
    bs = cfg.training.batch_size
    space["training.batch_size"] = sorted({max(1, bs // 2), bs, bs * 2})
    return space


# ===========================================================================
# Bewertung eines Versuchs
# ===========================================================================

@dataclass
class Trial:
    params: dict[str, Any]
    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    generation: int = 0
    steps: int = 0
    seed: int = 0
    seconds: float = 0.0
    error: str | None = None                 # vollständige Fehlermeldung (mit Ablauf), wenn der Versuch scheiterte
    note: str | None = None                  # Hinweis, z. B. „Metrik fehlt – Trainingsverlust genommen“, „Zeitlimit“
    measures: dict[str, float] = field(default_factory=dict)       # gemessen: parameters, seconds
    objectives: dict[str, float] = field(default_factory=dict)     # Mehrziel (alle als „kleiner ist besser“)
    repeats: list[float] = field(default_factory=list)             # Finalist: Scores aller Seeds
    mean: float | None = None
    std: float | None = None
    ci95: float | None = None                                      # Halbbreite des 95-%-Intervalls
    cached: bool = False                                           # aus dem Journal, nicht neu gerechnet
    inherited: bool = False                                        # Gewichte vom Elternteil geerbt (tensor.morph)
    state: dict | None = field(default=None, repr=False, compare=False)   # trainierte Gewichte (nur für Nachkommen)


@dataclass
class SearchResult:
    method: str
    metric: str
    mode: str
    trials: list[Trial] = field(default_factory=list)
    pbt_best: Any = field(default=None, repr=False)     # PBT: behaltenes Mitglied (Projekt + Einstellungen)
    full_steps: int = 0                                  # volles Budget (bei Successive Halving zählen nur diese Versuche)
    objectives: list[str] = field(default_factory=list)  # Mehrziel (nsga2)
    archive: dict = field(default_factory=dict)          # MAP-Elites: Zelle → (Score, Einheitspunkt)
    archive_axes: list[str] = field(default_factory=list)
    journal: str | None = None

    def _pool(self) -> list[Trial]:
        full = [t for t in self.trials if not self.full_steps or t.steps in (0, self.full_steps)]
        return full or self.trials

    @property
    def best(self) -> Trial:
        pool = self._pool()
        finals = [t for t in pool if t.mean is not None]
        if finals:                                           # Finalisten: nach Mittelwert über mehrere Seeds
            return min(finals, key=lambda t: t.mean)
        return min(pool, key=lambda t: t.score)

    @property
    def best_params(self) -> dict[str, Any]:
        return self.best.params

    def best_value(self) -> float:
        b = self.best
        value = b.mean if b.mean is not None else b.score
        return -value if self.mode == "max" else value

    @property
    def pareto(self) -> list[Trial]:
        """Nicht dominierte Versuche (nur bei Mehrziel-Suche, sonst leer)."""
        if not self.objectives:
            return []
        from .search_extra import non_dominated_sort

        vecs = [[t.objectives.get(n, math.inf) for n in self.objectives] for t in self.trials]
        vecs = [[v if math.isfinite(v) else 1e30 for v in row] for row in vecs]
        return [self.trials[i] for i in non_dominated_sort(vecs)[0]] if vecs else []

    def __str__(self) -> str:
        rows = sorted(self._pool(), key=lambda t: t.score)
        lines = [f"Suche '{self.method}': {len(self.trials)} Versuche, Ziel {self.metric} ({self.mode})",
                 f"  Bestes Ergebnis: {self.metric} = {format_number(self.best_value(), 4)}"
                 + (f" ± {format_number(self.best.ci95, 3)} (95 %, {len(self.best.repeats)} Seeds)"
                    if self.best.mean is not None and self.best.ci95 is not None and math.isfinite(self.best.ci95) else "")]
        for t in rows[:8]:
            val = -t.score if self.mode == "max" else t.score
            shown = ", ".join(f"{k.split('.')[-1]}={v}" for k, v in t.params.items())
            tag = "  (aus Journal)" if t.cached else ""
            lines.append(f"    {format_number(val, 4):>10}  (Gen. {t.generation})  {shown}{tag}")
        failed = [t for t in self.trials if t.error]
        if failed:
            lines.append(f"  ⚠ {len(failed)} Versuch(e) fehlgeschlagen, z. B.: {failed[0].error.strip().splitlines()[-1][:160]}")
        notes = sorted({t.note for t in self.trials if t.note})
        for n in notes:
            lines.append(f"  ⚠ {n}")
        if self.objectives:
            lines.append(f"  Pareto-Front ({', '.join(self.objectives)}): {len(self.pareto)} Versuche")
        if self.archive:
            lines.append(f"  MAP-Elites: {len(self.archive)} Zellen belegt (Achsen {', '.join(self.archive_axes)})")
        if self.journal:
            lines.append(f"  Journal: {self.journal}")
        lines.append("  Übernehmen: projekt.update(ergebnis.best_params) (bei apply_best automatisch)")
        return "\n".join(lines)


def _score_note(metrics: dict[str, float], metric: str, mode: str, history: list[dict],
                strict: bool = False) -> tuple[float, str | None]:
    """Bewertung eines Versuchs → (Score, Hinweis). Score: kleiner ist besser. Fehlt die Zielgröße, wird das **nicht
    stillschweigend** durch etwas anderes ersetzt: entweder Fehler (``strict``) oder deutlicher Hinweis."""
    value, note = metrics.get(metric), None
    if value is None:
        for row in reversed(history):
            if metric in row:
                value = row[metric]
                break
        if value is None and metric.endswith("loss"):
            for row in reversed(history):
                if "loss" in row:
                    value = row["loss"]
                    note = f"Zielgröße '{metric}' fehlt (keine Validierungsdaten?) – es wurde der Trainingsverlust verwendet"
                    break
    if value is None:
        known = sorted({k for k in list(metrics) + [k for row in history[-1:] for k in row] if isinstance(k, str)})
        msg = f"Zielgröße '{metric}' wurde im Versuch nicht gemessen. Vorhanden: {', '.join(known[:12]) or '–'}."
        if strict:
            raise ConfigError(msg, "workflow.search.metric")
        return math.inf, msg
    if strict and note:
        raise ConfigError(note, "workflow.search.metric")
    if not math.isfinite(float(value)):
        return math.inf, note or f"Zielgröße '{metric}' ist nicht endlich (NaN/Inf)"
    return (-float(value) if mode == "max" else float(value)), note


def _score(metrics: dict[str, float], metric: str, mode: str, history: list[dict]) -> float:
    return _score_note(metrics, metric, mode, history)[0]


def _trial_project(project: Any, params: dict[str, Any], steps: int, seed: int, timeout_s: float | None = None) -> Any:
    from ..project import Project

    cfg = project.config.copy()
    for path, value in params.items():
        cfg.set(path, value)
    cfg.training.max_steps = steps
    cfg.training.verbose = False
    cfg.training.seed = seed
    if timeout_s:
        cfg.training.max_minutes = float(timeout_s) / 60.0     # Zeitlimit je Versuch (Training endet sauber)
    cfg.deployment.show_after_training = False
    cfg.workflow.search.method = "none"
    if not getattr(cfg.training.procedure.build(), "nested_ok", True):
        cfg.training.procedure = "standard"             # braucht Zusatz-Eingaben (z. B. unbeschriftete Daten)
    q = Project(cfg)
    q._bundle = project._bundle
    return q


def _objective_values(names: list[str], metrics: dict[str, float], measures: dict[str, float]) -> dict[str, float]:
    from ..training.metrics import direction

    out = {}
    for n in names:
        v = metrics.get(n, measures.get(n))
        if v is None or not math.isfinite(float(v)):
            out[n] = math.inf
        else:
            out[n] = -float(v) if (direction(n) == "max" and n not in measures) else float(v)
    return out


def evaluate_params(project: Any, params: dict[str, Any], steps: int, metric: str, mode: str,
                    seed: int = 0, *, timeout_s: float | None = None, strict: bool = False,
                    objectives: list[str] | None = None, parent_state: dict | None = None,
                    keep_state: bool = False) -> Trial:
    """Ein Versuch. ``parent_state``: Gewichte eines Elternteils, die das neue Modell vor dem Training erbt
    (``tensor.morph`` – auch bei anderer Breite/Tiefe); ``keep_state``: trainierte Gewichte für Nachkommen behalten."""
    q = _trial_project(project, params, steps, seed, timeout_s)
    t0 = time.time()
    hist: list[dict] = []
    metrics: dict[str, float] = {}
    inherited = False
    try:
        if parent_state is not None:
            q.morph_from(parent_state)
            inherited = True
        hist = q.train()
        metrics = q.evaluate() if q.trainer is not None else {}
    except Exception:  # noqa: BLE001 - ungültige Kombination = schlechtester Wert, vollständige Meldung bleibt erhalten
        return Trial(params, math.inf, {}, steps=steps, seed=seed, seconds=time.time() - t0, error=traceback.format_exc())
    seconds = time.time() - t0
    measures = {"seconds": seconds}
    result = getattr(q, "last_result", None)                  # strukturiertes Ergebnis (training.result)
    if result is not None:
        measures["parameters"] = float(result.params)
        if result.macs_per_sample:
            measures["macs"] = float(result.macs_per_sample)  # Rechenaufwand je Beispiel – Ziel für nsga2
    elif q.model is not None:
        measures["parameters"] = float(sum(p.numel() for p in q.model.parameters()))
    score, note = _score_note(metrics, metric, mode, hist, strict)
    stopped = getattr(result, "stopped_by", None)
    if stopped == "time_limit" or (stopped is None and timeout_s and seconds >= timeout_s):
        note = (note + "; " if note else "") + f"Zeitlimit von {timeout_s or 0:g} s erreicht – Training vorzeitig beendet"
    state = None
    if keep_state and q.model is not None and math.isfinite(score):
        state = {k: v.detach().to("cpu", copy=True) for k, v in q.model.state_dict().items()}
    return Trial(params, score, metrics, steps=steps, seed=seed, seconds=seconds, note=note, measures=measures,
                 objectives=_objective_values(objectives, metrics, measures) if objectives else {},
                 inherited=inherited, state=state)


# ===========================================================================
# Verfahren
# ===========================================================================

def run_search(project: Any, cfg: Any = None, progress: bool = True) -> SearchResult:
    """Führt die in ``cfg`` (``SearchConfig``, Standard: ``workflow.search``) beschriebene Suche aus."""
    from . import search_extra as extra

    s = cfg if cfg is not None else project.config.workflow.search
    if s.mode == "auto":
        from ..training.metrics import direction

        s = s.copy()
        s.mode = direction(s.metric)
    method = s.method if s.method != "none" else "random"
    dims = parse_space(s.space or search_space_for(project, s.auto_space, s))
    if not dims:
        raise ConfigError("Leerer Suchraum.", "workflow.search.space")
    rng = random.Random(s.seed)
    result = SearchResult(method, s.metric, s.mode, full_steps=s.steps_per_trial)
    objectives = None
    if method == "nsga2":
        objectives = list(s.objectives) or [s.metric, "parameters"]
        result.objectives = objectives
    project.data()                       # Daten einmal laden, alle Versuche teilen sie
    journal = extra.Journal(s.journal, s.resume) if s.journal else None
    if journal is not None:
        journal.start(method, s.metric, s.mode)
        result.journal = str(journal.path)
    timeout = float(s.trial_timeout_s) if s.trial_timeout_s else None

    def say(text: str) -> None:
        if progress and project._verbose():
            print(text, flush=True)

    inherit = bool(getattr(s, "inherit_weights", False)) and method in INHERITING_METHODS

    def run_one(params: dict[str, Any], steps: int, seed: int, parent: Trial | None = None) -> Trial:
        """Ein Versuch – aus dem Journal, wenn derselbe schon gerechnet wurde, sonst neu (und ins Journal). Mit
        ``parent`` erbt das Modell dessen trainierte Gewichte (dann kein Journal-Treffer: das Ergebnis hängt vom
        Elternteil ab)."""
        key = extra.Journal.key(params, steps, seed) if journal is not None else None
        parent_state = parent.state if parent is not None else None
        if journal is not None and key in journal.cache and parent_state is None and not inherit:
            rec = journal.cache[key]
            journal.hits += 1
            score = rec.get("score")
            return Trial(params, math.inf if score is None else float(score), rec.get("metrics") or {}, steps=steps, seed=seed,
                         seconds=rec.get("sekunden") or 0.0, error=rec.get("fehler"), note=rec.get("hinweis"),
                         measures=rec.get("measures") or {}, cached=True,
                         objectives=_objective_values(objectives, rec.get("metrics") or {}, rec.get("measures") or {})
                         if objectives else {})
        t = evaluate_params(project, params, steps, s.metric, s.mode, seed, timeout_s=timeout, strict=s.strict_metric,
                            objectives=objectives, parent_state=parent_state, keep_state=inherit)
        if journal is not None:
            journal.append(extra.trial_record(len(result.trials), key, t))
        return t

    def evaluate(units: list[float], generation: int, steps: int | None = None, seed: int | None = None,
                 parent: Trial | None = None) -> Trial:
        params = {d.path: d.value(u) for d, u in zip(dims, units)}
        steps = steps or s.steps_per_trial
        seed = s.seed + len(result.trials) if seed is None else seed
        t = run_one(params, steps, seed, parent if inherit else None)
        t.generation = generation
        result.trials.append(t)
        if hasattr(project, "events"):
            project.events.publish("suche.versuch", nr=len(result.trials), verfahren=method, generation=generation, params=params,
                                   score=t.score if math.isfinite(t.score) else None, schritte=steps, aus_journal=t.cached)
        val = -t.score if s.mode == "max" else t.score
        flag = " ⚠" if (t.error or t.note) else ""
        say(f"  Versuch {len(result.trials):>3} (Gen. {generation}{', ' + str(steps) + ' Schritte' if steps != s.steps_per_trial else ''}):"
            f" {s.metric}={val:.4g}  " + ", ".join(f"{k.split('.')[-1]}={v}" for k, v in params.items())
            + flag + ("  [Journal]" if t.cached else "") + ("  [geerbt]" if t.inherited else ""))
        return t

    start = [d.unit(_current(project, d.path)) for d in dims]
    if method == "random":
        evaluate(start, 0)
        for _ in range(s.trials - 1):
            evaluate([rng.random() for _ in dims], 0)
    elif method == "grid":
        grids = [d.grid() for d in dims]
        for combo in itertools.islice(itertools.product(*grids), s.trials):
            evaluate([d.unit(v) for d, v in zip(dims, combo)], 0)
    elif method == "evolution":
        _evolution(dims, s, rng, evaluate, start, inherit)
    elif method == "pso":
        _pso(dims, s, rng, evaluate, start)
    elif method == "pbt":
        _pbt(project, dims, s, rng, result, say, journal)
    elif method in EXTRA_METHODS:
        getattr(extra, EXTRA_METHODS[method])(dims, s, rng, evaluate, start, result, say)
    else:
        raise ConfigError(f"Unbekanntes Suchverfahren '{method}'.", "workflow.search.method")
    if s.finalists > 0 and method != "pbt" and result.trials:
        extra.rerun_finalists(s, result, lambda params, offset: run_one(params, s.steps_per_trial, s.seed + offset).score, say)
    if journal is not None and journal.hits:
        say(f"  {journal.hits} Versuche aus dem Journal übernommen (nicht neu gerechnet)")
    for t in result.trials:                               # geerbte Gewichte nicht über die Suche hinaus festhalten
        t.state = None
    best_pbt = result.pbt_best
    if s.apply_best and best_pbt is not None:
        # PBT hat schon trainiert: Modell behalten (ein update() würde es verwerfen) und genau seine
        # Einstellungen übernehmen – nicht die eines früheren Durchgangs.
        trained = best_pbt["project"]
        project.config.update(best_pbt["params"])
        project.model, project.trainer = trained.model, trained.trainer
        project.history = list(trained.history)
        if hasattr(project, "_structure_signature"):
            project._built_from = project._structure_signature()
        say(f"  ✓ Bestes PBT-Modell samt Einstellungen übernommen: {best_pbt['params']}")
    elif s.apply_best and result.trials and math.isfinite(result.best.score):
        project.update(result.best_params)
        say(f"  ✓ Beste Einstellungen übernommen: {result.best_params}")
    return result


#: Verfahren, deren Nachkommen Gewichte eines Elternteils erben können (workflow.search.inherit_weights).
INHERITING_METHODS = ("evolution",)

EXTRA_METHODS = {"tpe": "run_tpe", "cmaes": "run_cmaes", "asha": "run_asha", "hyperband": "run_hyperband",
                 "nsga2": "run_nsga2", "island": "run_island", "map_elites": "run_map_elites"}


def _current(project: Any, path: str) -> Any:
    try:
        return project.config.get(path)
    except Exception:  # noqa: BLE001
        return None


def _evolution(dims, s, rng, evaluate, start, inherit: bool = False) -> None:
    """Genetischer Algorithmus mit Elitismus, Turnier-Selektion, gleichmäßiger Kreuzung und Gauß-Mutation.

    ``inherit``: jeder Nachkomme erbt die trainierten Gewichte des besseren Elternteils (``tensor.morph`` – auch bei
    mutierter Breite/Tiefe) und trainiert von dort weiter, statt von vorn – so wird jede Generation billiger."""
    pop = [start] + [[rng.random() for _ in dims] for _ in range(s.population - 1)]
    scored = []
    for ind in pop:
        t = evaluate(ind, 0)
        scored.append((t.score, ind, t))
    for gen in range(1, s.generations):
        scored.sort(key=lambda x: x[0])
        children = []

        def pick(pool=scored):
            a, b = rng.sample(pool, 2) if len(pool) > 1 else (pool[0], pool[0])
            return a if a[0] <= b[0] else b
        while len(children) < s.population - 1:          # Platz 1: Elitismus – der Beste überlebt unverändert
            mother, father = pick(), pick()
            child = [m if rng.random() < 0.5 else f for m, f in zip(mother[1], father[1])]
            child = [min(1.0, max(0.0, c + rng.gauss(0, 0.15))) if rng.random() < 0.4 else c for c in child]
            parent = mother if mother[0] <= father[0] else father
            children.append((child, parent[2] if inherit else None))
        nxt = [scored[0]]
        for child, parent in children:
            t = evaluate(child, gen, parent=parent)
            nxt.append((t.score, child, t))
        if inherit:                                       # Gewichte nur der aktuellen Population behalten (Speicher)
            alive = {id(entry[2]) for entry in nxt}
            for entry in scored:
                if id(entry[2]) not in alive:
                    entry[2].state = None
        scored = nxt


def _pso(dims, s, rng, evaluate, start) -> None:
    """Partikelschwarm-Optimierung (Trägheit 0.7, kognitiv 1.5, sozial 1.5) im Einheitswürfel."""
    n = len(dims)
    pos = [start] + [[rng.random() for _ in range(n)] for _ in range(s.population - 1)]
    vel = [[rng.uniform(-0.2, 0.2) for _ in range(n)] for _ in pos]
    scores = [evaluate(p, 0).score for p in pos]
    best_pos = [list(p) for p in pos]
    best_score = list(scores)
    g = min(range(len(pos)), key=lambda i: best_score[i])
    for gen in range(1, s.generations):
        for i in range(len(pos)):
            for d in range(n):
                r1, r2 = rng.random(), rng.random()
                vel[i][d] = (0.7 * vel[i][d] + 1.5 * r1 * (best_pos[i][d] - pos[i][d])
                             + 1.5 * r2 * (best_pos[g][d] - pos[i][d]))
                vel[i][d] = max(-0.5, min(0.5, vel[i][d]))
                pos[i][d] = min(1.0, max(0.0, pos[i][d] + vel[i][d]))
            sc = evaluate(pos[i], gen).score
            if sc < best_score[i]:
                best_score[i], best_pos[i] = sc, list(pos[i])
        g = min(range(len(pos)), key=lambda i: best_score[i])


def _apply_optimizer_hparams(trainer: Any, old: dict[str, Any], new: dict[str, Any]) -> None:
    """Geänderte Optimizer-Einstellungen **direkt in die laufenden Optimizer** schreiben (die Konfiguration allein
    wirkt erst bei einem neuen Optimizer). Lernraten behalten ihr Verhältnis je Parametergruppe."""
    for path, value in new.items():
        key = path.rsplit(".", 1)[-1]
        if ".optimizer" not in path:
            continue
        for opt in trainer.optimizers.values():
            for g in getattr(opt, "param_groups", []):
                if key == "lr" and old.get(path):
                    ratio = float(value) / float(old[path])
                    g["lr"] = g["lr"] * ratio
                    if "initial_lr" in g:
                        g["initial_lr"] = g["initial_lr"] * ratio
                elif key in g and key != "lr":
                    g[key] = value


def _copy_optimizer_state(loser: Any, winner: Any) -> None:
    """Optimierer-Zustand (Momente, Schrittzähler …) **je Parameter** vom Sieger zum Verlierer übertragen. Beide haben
    dieselbe Architektur; die Parametergruppen dürfen sich unterscheiden (z. B. gibt es bei weight_decay=0 keine
    getrennte Gruppe) – deshalb wird nicht der ganze ``state_dict`` kopiert."""
    import torch

    pmap = dict(zip(winner["project"].model.parameters(), loser["project"].model.parameters()))
    for key, wopt in winner["project"].trainer.optimizers.items():
        lopt = loser["project"].trainer.optimizers.get(key)
        if lopt is None or not hasattr(wopt, "state"):
            continue
        for w_param, st in wopt.state.items():
            l_param = pmap.get(w_param)
            if l_param is None:
                continue
            lopt.state[l_param] = {k: (v.detach().clone().to(l_param.device) if torch.is_tensor(v) else copy.deepcopy(v))
                                   for k, v in st.items()}


def _explore(dim: Dim, value: Any, rng: random.Random) -> Any:
    """Explore-Schritt: Zahlen um ±10 % des Bereichs verschieben, Auswahllisten **mit Umschaltwahrscheinlichkeit** ändern
    (früher blieb eine Auswahl mit wenigen Werten durch die kleine Verschiebung immer gleich)."""
    if dim.choices is not None:
        if len(dim.choices) < 2:
            return value
        if rng.random() < 0.5:
            return copy.deepcopy(rng.choice([c for c in dim.choices if c != value] or dim.choices))
        i = dim.choices.index(value) if value in dim.choices else 0
        return copy.deepcopy(dim.choices[min(len(dim.choices) - 1, max(0, i + rng.choice([-1, 1])))])
    return dim.value(dim.unit(value) + rng.choice([-0.1, 0.1]) + rng.uniform(-0.03, 0.03))


def _pbt(project, dims, s, rng, result: SearchResult, say, journal=None) -> None:
    """Population Based Training: Exploit (Gewichte **und Optimierer-/EMA-Zustand** der Besten kopieren) + Explore
    (Einstellungen variieren). Jedes Mitglied behält seinen Trainer über alle Runden (``train(keep_trainer=True)``)."""
    from . import search_extra as extra

    tdims = [d for d in dims if d.path.startswith("training.") and d.path != "training.batch_size"]
    if not tdims:
        raise ConfigError("PBT verändert Einstellungen während des Trainings – der Suchraum braucht mindestens eine "
                          "'training.*'-Einstellung (z. B. training.optimizer.lr).", "workflow.search.space")
    timeout = float(s.trial_timeout_s) if s.trial_timeout_s else None
    members = []
    for i in range(s.population):
        params = {d.path: d.value(rng.random() if i else d.unit(_current(project, d.path))) for d in tdims}
        q = _trial_project(project, params, s.steps_per_trial, s.seed + i, timeout)
        q.build()
        members.append({"project": q, "params": params, "score": math.inf})
    for gen in range(s.generations):
        for i, m in enumerate(members):
            q = m["project"]
            t0 = time.time()
            try:
                hist = q.train(keep_trainer=True)
                metrics = q.evaluate()
                m["score"], note = _score_note(metrics, s.metric, s.mode, hist, s.strict_metric)
                err = None
            except ConfigError:
                raise
            except Exception:  # noqa: BLE001 - Mitglied ausgefallen: schlechtester Wert, volle Meldung bleibt
                metrics, note, err = {}, None, traceback.format_exc()
                m["score"] = math.inf
            trial = Trial(dict(m["params"]), m["score"], metrics, gen, steps=s.steps_per_trial, seed=s.seed + i,
                          seconds=time.time() - t0, error=err, note=note)
            result.trials.append(trial)
            if journal is not None:
                journal.append(extra.trial_record(len(result.trials) - 1, f"pbt:{gen}:{i}", trial))
        members.sort(key=lambda m: m["score"])
        best = members[0]
        say(f"  PBT Runde {gen + 1}/{s.generations}: bestes {s.metric}="
            f"{(-best['score'] if s.mode == 'max' else best['score']):.4g}  {best['params']}")
        if gen == s.generations - 1:
            break
        k = max(1, len(members) // 4)
        for loser, winner in zip(members[-k:], members[:k]):
            if math.isfinite(winner["score"]):
                _exploit_explore(loser, winner, tdims, rng)
    result.pbt_best = members[0]          # Modell + genau die Einstellungen, mit denen es trainiert wurde


def _exploit_explore(loser: dict[str, Any], winner: dict[str, Any], tdims: list[Dim], rng: random.Random) -> None:
    """Ein PBT-Tausch: der Verlierer übernimmt Gewichte, Optimierer- und EMA-Zustand des Siegers (Exploit) und
    trainiert mit leicht veränderten Einstellungen des Siegers weiter (Explore)."""
    lq, wq = loser["project"], winner["project"]
    lq.model.load_state_dict(wq.model.state_dict())                                  # Exploit: Gewichte …
    lt, wt = lq.trainer, wq.trainer
    _copy_optimizer_state(loser, winner)                                             # … Optimierer-Zustand …
    if getattr(lt, "ema", None) is not None and getattr(wt, "ema", None) is not None:   # … und EMA
        lt.ema.shadow = {n: v.clone() for n, v in wt.ema.shadow.items()}
    # Bezug für das Umrechnen der Lernrate sind die Werte, mit denen der *laufende Optimierer des Verlierers* noch
    # arbeitet – nicht die des Siegers (nur der Zustand je Parameter wurde kopiert, die Parametergruppen nicht).
    old = dict(loser["params"])
    params = {d.path: _explore(d, winner["params"][d.path], rng) for d in tdims}      # Explore
    loser["params"] = params
    for path, value in params.items():
        lq.config.set(path, value)                    # direkt: Modell bleibt erhalten
    _apply_optimizer_hparams(lt, old, params)
