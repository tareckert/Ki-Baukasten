"""
ki_baukasten.training.procedures
================================

**Trainingsarten** (Registry ``procedure``, Einstellung ``training.procedure``) – *wie* ein Training abläuft, über
den einzelnen Lauf hinaus. Das Paradigma (``training.paradigm``) legt fest, *was* gelernt wird (überwacht,
Sprachmodell, GAN …); die Trainingsart legt den Ablauf drumherum fest::

    projekt.set("training.procedure", "mehrfach")                         # 3 Starts, der beste bleibt
    projekt.set("training.procedure", {"name": "fortschreitend", "args": {"stages": 3}})
    projekt.set("training.procedure", {"name": "feinabstimmung", "args": {"source": "ausgaben/basis"}})
    ergebnis = projekt.train()
    ergebnis.procedure                                                     # was die Trainingsart getan hat

=====================  =================================================================================
Trainingsart           Ablauf
=====================  =================================================================================
``standard``           ein Lauf (wie bisher)
``selbstoptimierend``  ein Lauf mit Reglern (``training.autopilot``; ohne eigene Auswahl die empfohlenen)
``mehrfach``           mehrere Starts mit verschiedenen Seeds, das beste Modell bleibt (Best-of-N)
``fortschreitend``     erst kleine Modelle, dann wachsen (Gewichte werden geerbt, ``tensor.morph``) – spart
                       Rechenzeit gegenüber dem Training des großen Modells von Anfang an
``feinabstimmung``     Gewichte aus einem gespeicherten Projekt/einer Datei übernehmen, mit kleinerer Lernrate,
                       optional eingefrorenem Rumpf, schrittweisem Auftauen und schichtweisen Lernraten
``halbueberwacht``     normal trainieren, dann sichere Vorhersagen auf unbeschrifteten Daten als Labels
                       übernehmen und nachtrainieren (``train(unlabeled_data=…)``)
``foederiert``         föderiertes Lernen mit simulierten Teilnehmern (``workflow.federated``)
``destillation``       erst einen größeren Lehrer trainieren (oder laden), dann dieses Modell von ihm lernen
=====================  =================================================================================

Regeln
------
* Änderungen an der Konfiguration gelten nur während der Trainingsart und werden danach zurückgesetzt (z. B. die
  kleinere Lernrate der Feinabstimmung); was geschah, steht in ``ergebnis.procedure``.
* ``train(keep_trainer=True)`` setzt einen laufenden Trainer fort – die Trainingsart gilt nur für frische Läufe.
* Kreuzvalidierung, Suche und Model Soup trainieren ihre Teilmodelle mit derselben Trainingsart, außer sie
  braucht zusätzliche Eingaben (``halbueberwacht``, ``foederiert``) – dann normal.

Eigene Trainingsarten: von ``Procedure`` ableiten, ``run(projekt, train_data, val_data, hold_out_test)`` schreiben
(``projekt._train_once(...)`` ist ein einzelner Lauf) und mit ``register("procedure", ...)`` anmelden.
"""

from __future__ import annotations

import contextlib
import copy
import math
from typing import Any, Iterator

from ..core import BaseConfig, ConfigError, Level, Param, T, create_registry
from .autopilot import RECOMMENDED

PROCEDURES = create_registry(
    "procedure",
    "Trainingsarten",
    T(
        "Ablauf des Trainings über den einzelnen Lauf hinaus.",
        "Mehrfachstart, Wachsen, Feinabstimmung, Halbüberwachung, Föderation, Destillation – auswählbar statt "
        "von Hand nachgebaut.",
        "standard für einen Lauf; die anderen je nach Ziel.",
    ),
    context_doc="factory(args) -> Procedure (run(projekt, train_data, val_data, hold_out_test) -> TrainResult)",
)


def _snapshot(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, list):
        return [_snapshot(v) for v in value]
    return copy.deepcopy(value)


@contextlib.contextmanager
def temporary_settings(cfg: BaseConfig, changes: dict[str, Any]) -> Iterator[None]:
    """Einstellungen für die Dauer des Blocks ändern und danach exakt zurücksetzen."""
    old: dict[str, Any] = {}
    try:
        for path, value in changes.items():
            old[path] = _snapshot(cfg.get(path))
            cfg.set(path, value)
        yield
    finally:
        for path, value in reversed(list(old.items())):
            cfg.set(path, value)


class Procedure:
    """Basis: ein normaler Lauf. ``nested_ok = False``: Teilmodelle (Kreuzvalidierung …) trainieren normal."""

    key = "standard"
    nested_ok = True

    def __init__(self, a: BaseConfig | None = None):
        self.a = a

    def run(self, project: Any, train_data: Any, val_data: Any, hold_out_test: bool, **extra: Any) -> Any:
        return project._train_once(train_data, val_data, hold_out_test)

    @staticmethod
    def note(result: Any, **info: Any) -> Any:
        if result is not None:
            result.procedure = {**(getattr(result, "procedure", None) or {}), **info}
        return result


class NoArgs(BaseConfig):
    pass


# ===========================================================================
# selbstoptimierend
# ===========================================================================

class SelfOptimizingConfig(BaseConfig):
    controllers = Param(list(RECOMMENDED), item_type=str, tooltip=T(
        "Regler, wenn training.autopilot.controllers leer ist (eigene Auswahl dort hat Vorrang).",
        "Empfohlene Mischung aus Lernrate, Clipping, Stabilität, Regularisierung.", "Standard lassen."))
    stop_hopeless = Param(False, tooltip=T(
        "Zusätzlich aussichtslose Läufe früh beenden (Regler stop_hopeless).", "Spart Rechenzeit.",
        "Suchen, viele Läufe."))


class SelfOptimizing(Procedure):
    """Ein Lauf mit Reglern – die Auswahl liefert ``autopilot.build_controllers`` aus dieser Trainingsart."""

    def run(self, project: Any, train_data: Any, val_data: Any, hold_out_test: bool, **extra: Any) -> Any:
        result = project._train_once(train_data, val_data, hold_out_test)
        names = sorted({a["controller"] for a in getattr(result, "adjustments", [])})
        return self.note(result, name="selbstoptimierend", aktive_regler=[c.key for c in project.trainer.controllers],
                         angepasst_von=names)


# ===========================================================================
# mehrfach
# ===========================================================================

class MultiStartConfig(BaseConfig):
    runs = Param(3, min=2, max=50, tooltip=T(
        "Anzahl Starts mit verschiedenen Seeds.", "Glück beim Startpunkt zählt bei kleinen Daten viel.", "3–5."))
    seed_step = Param(1, min=1, level=Level.ADVANCED, tooltip=T(
        "Abstand der Seeds (training.seed + i · Schritt).", "Reproduzierbar verschiedene Starts.", "1."))
    criterion = Param("bester_wert", choices={
        "bester_wert": "bester Wert der beobachteten Kennzahl während des Laufs",
        "endwert": "Wert am Ende des Laufs"}, tooltip=T(
        "Woran der beste Lauf erkannt wird.", "Mit Early Stopping/restore_best ist bester_wert passend.",
        "bester_wert."))


class MultiStart(Procedure):
    def run(self, project: Any, train_data: Any, val_data: Any, hold_out_test: bool, **extra: Any) -> Any:
        from .metrics import direction

        a = self.a
        cfg = project.config
        seed0 = cfg.training.seed or 0
        best: tuple | None = None
        runs: list[dict[str, Any]] = []
        for i in range(a.runs):
            seed = seed0 + i * a.seed_step
            project.model, project.trainer = None, None            # frischer Start mit eigenem Seed
            with temporary_settings(cfg, {"training.seed": seed}):
                result = project._train_once(train_data, val_data, hold_out_test)
            score = result.best if a.criterion == "bester_wert" else result.final.get(result.monitor or "")
            runs.append({"lauf": i + 1, "seed": seed, "kennzahl": result.monitor, "wert": score,
                         "schritte": result.steps, "sekunden": round(result.seconds, 3)})
            if project._verbose():
                print(f"  Mehrfachstart {i + 1}/{a.runs} (Seed {seed}): {result.monitor}={score}")
            better = best is None or (score is not None and (best[0] is None or (
                score > best[0] if direction(result.monitor or "loss") == "max" else score < best[0])))
            if better:
                best = (score, i, result, project.model, project.trainer, project.history)
        assert best is not None
        _, idx, result, project.model, project.trainer, project.history = best
        project.last_result = result
        return self.note(result, name="mehrfach", laeufe=runs, gewaehlt=idx + 1)


# ===========================================================================
# fortschreitend
# ===========================================================================

class ProgressiveConfig(BaseConfig):
    stages = Param(2, min=2, max=5, tooltip=T(
        "Anzahl Stufen (die letzte ist das eingestellte Modell).", "Mehr Stufen = sanfteres Wachsen.", "2–3."))
    start_width = Param(0.5, min=0.1, max=1.0, tooltip=T(
        "Breite der ersten Stufe (Anteil der eingestellten Breite).", "Kleine Modelle lernen das Grobe billig.",
        "0.5."))
    start_depth = Param(0.5, min=0.1, max=1.0, tooltip=T(
        "Tiefe der ersten Stufe (Anteil der Schichten).", "Weniger Schichten = schneller.", "0.5."))
    first_share = Param(0.3, min=0.05, max=0.9, tooltip=T(
        "Anteil der Trainingsschritte für alle Stufen vor der letzten.", "Rest bekommt das volle Modell.", "0.2–0.4."))
    deeper = Param("copy", choices={"copy": "neue Schichten erben von der nächstliegenden",
                                    "init": "neue Schichten starten frisch"}, level=Level.ADVANCED, tooltip=T(
        "Wie neu hinzukommende Schichten beginnen.", "copy erhält mehr vom Gelernten.", "copy."))


def total_steps(project: Any, train_data: Any) -> int:
    """Geplante Optimierungsschritte des Laufs (``max_steps`` oder Epochen × Batches ÷ Akkumulation)."""
    t = project.config.training
    if t.max_steps:
        return int(t.max_steps)
    from .data_utils import as_dataset

    data = train_data if train_data is not None else project.data().train
    try:
        n = len(as_dataset(data))
    except TypeError as exc:
        raise ConfigError("Für diese Trainingsart training.max_steps setzen (Datenstrom ohne Länge).",
                          "training.max_steps") from exc
    batches = math.ceil(n * (1 - t.validation_split) / t.batch_size) if train_data is None else math.ceil(n / t.batch_size)
    return max(1, t.epochs * math.ceil(batches / t.gradient_accumulation_steps))


def _child(project: Any, model: Any, steps: int, name: str) -> Any:
    cfg = project.config.copy()
    cfg.model = model
    cfg.module_rules, cfg.tensor_rules = [], []      # Regeln beziehen sich auf die Namen des großen Modells
    cfg.name = name
    cfg.training.max_steps = steps
    cfg.training.procedure = "standard"
    cfg.deployment.show_after_training = False
    q = type(project)(cfg)
    q._bundle = project._bundle
    q._loggers = list(project._loggers)
    q.test_data, q._test_split = project.test_data, project._test_split
    return q


class Progressive(Procedure):
    def run(self, project: Any, train_data: Any, val_data: Any, hold_out_test: bool, **extra: Any) -> Any:
        from .continual import shrink_config

        a = self.a
        cfg = project.config
        total = total_steps(project, train_data)
        per_stage = max(1, int(total * a.first_share / (a.stages - 1)))
        if project.model is None:
            project.build(data_info=project._given_info(train_data))
        full = sum(p.numel() for p in project.model.parameters())
        stages: list[dict[str, Any]] = []
        prev = None
        for s in range(a.stages - 1):
            f = s / (a.stages - 1)
            width = a.start_width + (1 - a.start_width) * f
            depth = a.start_depth + (1 - a.start_depth) * f
            child = _child(project, shrink_config(cfg.model, width, depth), per_stage, f"{cfg.name}_stufe{s + 1}")
            child.build(data_info=project._given_info(train_data))
            n = sum(p.numel() for p in child.model.parameters())
            if n >= full:
                project._note("Trainingsart 'fortschreitend': dieses Modell lässt sich nicht verkleinern – "
                              "normales Training.")
                return self.note(project._train_once(train_data, val_data, hold_out_test), name="fortschreitend",
                                 stufen=[], hinweis="nicht verkleinerbar")
            if prev is not None:
                child.morph_from(prev, deeper=a.deeper)
            result = child._train_once(train_data, val_data, hold_out_test)
            stages.append({"stufe": s + 1, "breite": round(width, 3), "tiefe": round(depth, 3), "parameter": n,
                           "schritte": result.steps, "bester_wert": result.best, "kennzahl": result.monitor})
            if project._verbose():
                print(f"  Fortschreitend: Stufe {s + 1}/{a.stages} mit {n:,} Parametern ({result.steps} Schritte)")
            prev = child
        report = project.morph_from(prev, deeper=a.deeper)
        rest = max(1, total - per_stage * (a.stages - 1))
        with temporary_settings(cfg, {"training.max_steps": rest}):
            result = project._train_once(train_data, val_data, hold_out_test)
        stages.append({"stufe": a.stages, "breite": 1.0, "tiefe": 1.0, "parameter": full, "schritte": result.steps,
                       "bester_wert": result.best, "kennzahl": result.monitor})
        return self.note(result, name="fortschreitend", stufen=stages, geerbt=str(report).splitlines()[0],
                         schritte_gesamt=sum(st["schritte"] for st in stages))


# ===========================================================================
# feinabstimmung
# ===========================================================================

class FineTuneConfig(BaseConfig):
    source = Param(None, type=str, nullable=True, tooltip=T(
        "Gespeichertes Projekt (Ordner) oder Gewichtsdatei, deren Gewichte übernommen werden.",
        "Startpunkt der Feinabstimmung – passende Tensoren werden kopiert, andere angepasst (tensor.morph).",
        "Pflicht."))
    lr_factor = Param(0.1, min=1e-4, max=1.0, tooltip=T(
        "Faktor auf die Lernrate während der Feinabstimmung.", "Kleine Schritte bewahren das Gelernte.", "0.05–0.3."))
    freeze = Param("nichts", choices={
        "nichts": "alle Gewichte lernen",
        "rumpf": "nur der Kopf (letzte Schicht) lernt, der Rest bleibt fest",
        "schrittweise": "erst der Kopf, dann nach und nach tiefere Schichten (Callback gradual_unfreeze)"},
        tooltip=T("Was eingefroren wird.", "Wenige Daten: mehr einfrieren.", "nichts; wenig Daten: rumpf."))
    layerwise_decay = Param(None, type=float, min=0.1, max=1.0, nullable=True, tooltip=T(
        "Schichtweiser Lernraten-Abfall (LLRD) während der Feinabstimmung (None = wie eingestellt).",
        "Frühe Schichten lernen langsamer.", "0.7–0.9."))
    deeper = Param("copy", choices={"copy": "neue Schichten erben", "init": "neue Schichten frisch"},
                   level=Level.ADVANCED, tooltip=T("Falls das Modell tiefer ist als die Quelle.", "", "copy."))


def head_prefix(model: Any) -> str:
    """Name des Ausgabe-Moduls (``head``/``lm_head``/``classifier`` oder das Modul des letzten Parameters)."""
    for name in ("head", "lm_head", "classifier", "fc", "output"):
        if any(n == name or n.startswith(name + ".") for n, _ in model.named_parameters()):
            return name
    names = [n for n, _ in model.named_parameters()]
    return names[-1].rsplit(".", 1)[0] if names else ""


class FineTune(Procedure):
    def run(self, project: Any, train_data: Any, val_data: Any, hold_out_test: bool, **extra: Any) -> Any:
        a = self.a
        if not a.source:
            raise ConfigError("Trainingsart 'feinabstimmung' braucht eine Quelle: training.procedure.source = "
                              "Ordner eines gespeicherten Projekts oder Gewichtsdatei.", "training.procedure.source")
        cfg = project.config
        if project.model is None:
            project.build(data_info=project._given_info(train_data))
        report = project.morph_from(a.source, deeper=a.deeper)
        changes: dict[str, Any] = {}
        lr = getattr(cfg.training.optimizer.args, "lr", None)
        if lr is not None:
            changes["training.optimizer.lr"] = float(lr) * a.lr_factor
        if a.layerwise_decay is not None:
            changes["training.layerwise_lr_decay"] = a.layerwise_decay
        if a.freeze == "schrittweise":
            cbs = _snapshot(cfg.training.callbacks)
            if not any(c.get("name") == "gradual_unfreeze" for c in cbs):
                changes["training.callbacks"] = cbs + [{"name": "gradual_unfreeze"}]
        frozen: list[Any] = []
        if a.freeze == "rumpf":
            head = head_prefix(project.model)
            for n, p in project.model.named_parameters():
                if p.requires_grad and not (n == head or n.startswith(head + ".")):
                    p.requires_grad_(False)
                    frozen.append(p)
        try:
            with temporary_settings(cfg, changes):
                result = project._train_once(train_data, val_data, hold_out_test)
        finally:
            for p in frozen:
                p.requires_grad_(True)
        return self.note(result, name="feinabstimmung", quelle=a.source, geerbt=str(report).splitlines()[0],
                         lernrate=changes.get("training.optimizer.lr"), eingefroren=len(frozen), modus=a.freeze)


# ===========================================================================
# halbueberwacht
# ===========================================================================

class SemiSupervisedConfig(BaseConfig):
    threshold = Param(0.95, min=0.5, max=0.9999, tooltip=T(
        "Mindest-Wahrscheinlichkeit, ab der eine Vorhersage als Label übernommen wird.",
        "Hoch = wenige, aber verlässliche Pseudo-Labels.", "0.9–0.98."))
    rounds = Param(1, min=1, max=10, tooltip=T(
        "Runden aus Vorhersagen und Nachtrainieren.", "Mehr Runden übernehmen schrittweise mehr Beispiele.", "1–3."))


class SemiSupervised(Procedure):
    nested_ok = False

    def run(self, project: Any, train_data: Any, val_data: Any, hold_out_test: bool, **extra: Any) -> Any:
        unlabeled = extra.get("unlabeled_data")
        if unlabeled is None:
            raise ConfigError("Trainingsart 'halbueberwacht' braucht unbeschriftete Daten: "
                              "projekt.train(unlabeled_data=eingaben).", "training.procedure")
        result = project._train_once(train_data, val_data, hold_out_test)
        report = project.pseudo_label(unlabeled, self.a.threshold, self.a.rounds)
        final = project.last_result or result
        return self.note(final, name="halbueberwacht", runden=report.get("runden", []))


# ===========================================================================
# foederiert
# ===========================================================================

class Federated(Procedure):
    nested_ok = False

    def run(self, project: Any, train_data: Any, val_data: Any, hold_out_test: bool, **extra: Any) -> Any:
        import time

        from .result import TrainResult

        if train_data is not None:
            raise ConfigError("Trainingsart 'foederiert' nutzt den konfigurierten Datensatz (verteilt auf simulierte "
                              "Teilnehmer) – ohne train_data aufrufen.", "training.procedure")
        start = time.time()
        history = project.federated_train()
        result = TrainResult(history, seconds=time.time() - start, stopped_by="foederiert",
                             params=sum(p.numel() for p in project.model.parameters()))
        project.last_result = result
        f = project.config.workflow.federated
        return self.note(result, name="foederiert", teilnehmer=getattr(f, "clients", None),
                         runden=getattr(f, "rounds", None))


# ===========================================================================
# destillation
# ===========================================================================

class DistillProcedureConfig(BaseConfig):
    teacher = Param(None, type=str, nullable=True, tooltip=T(
        "Gespeichertes Lehrer-Projekt (Ordner). None = einen breiteren Lehrer zuerst selbst trainieren.",
        "Der Lehrer gibt weiche Ziele vor, von denen dieses Modell lernt.", "None oder ein vorhandenes Projekt."))
    teacher_width = Param(2.0, min=1.0, max=8.0, tooltip=T(
        "Breite des selbst trainierten Lehrers (Vielfaches dieses Modells).", "Größerer Lehrer = mehr Wissen.",
        "2–4."))
    teacher_steps = Param(None, type=int, min=1, nullable=True, tooltip=T(
        "Trainingsschritte des Lehrers (None = wie dieses Training).", "", "None."))
    temperature = Param(2.0, min=0.1, tooltip=T(
        "Temperatur der weichen Ziele.", "Höher = mehr Information über Ähnlichkeiten.", "2–4."))
    alpha = Param(0.7, min=0.0, max=1.0, tooltip=T(
        "Anteil des Lehrer-Verlusts (Rest: echte Labels).", "", "0.5–0.9."))


class Distill(Procedure):
    def run(self, project: Any, train_data: Any, val_data: Any, hold_out_test: bool, **extra: Any) -> Any:
        from .continual import shrink_config

        a = self.a
        cfg = project.config
        if a.teacher:
            teacher_project = type(project).load(a.teacher)
            info = {"quelle": a.teacher}
        else:
            steps = a.teacher_steps or total_steps(project, train_data)
            teacher_project = _child(project, shrink_config(cfg.model, a.teacher_width, 1.0), steps,
                                     f"{cfg.name}_lehrer")
            t_result = teacher_project._train_once(train_data, val_data, hold_out_test)
            info = {"breite": a.teacher_width, "schritte": t_result.steps, "bester_wert": t_result.best,
                    "kennzahl": t_result.monitor}
        teacher = teacher_project._ensure_model()
        teacher.eval()
        info["parameter"] = sum(p.numel() for p in teacher.parameters())
        args = {"temperature": a.temperature, "alpha": a.alpha}
        old_teacher = project._teacher
        project._teacher = teacher
        try:
            with temporary_settings(cfg, {"training.paradigm": {"name": "distillation", "args": args}}):
                project.trainer = None
                result = project._train_once(train_data, val_data, hold_out_test)
        finally:
            project._teacher = old_teacher
        return self.note(result, name="destillation", lehrer=info)


# ===========================================================================
# Registrierung
# ===========================================================================

def _register(name: str, cls: type, config: type[BaseConfig], tooltip: Any, level: Level = Level.BASIC) -> None:
    def factory(a: BaseConfig) -> Procedure:
        p = cls(a)
        p.key = name
        return p

    PROCEDURES.register(name, factory, config=config, tooltip=tooltip, level=level)


_register("standard", Procedure, NoArgs, T(
    "Ein normaler Trainingslauf.", "Einfach und reproduzierbar.", "Standard."))
_register("selbstoptimierend", SelfOptimizing, SelfOptimizingConfig, T(
    "Ein Lauf mit Reglern, die Lernrate, Clipping, Stabilität und Regularisierung nachführen.",
    "Weniger Raten bei Einstellungen; jede Anpassung steht im Ergebnis.", "Neue Aufgaben, automatische Systeme."))
_register("mehrfach", MultiStart, MultiStartConfig, T(
    "Mehrere Starts mit verschiedenen Seeds; das beste Modell bleibt.",
    "Glück beim Startpunkt wird ausgeglichen.", "Kleine Datensätze, wichtige Modelle."))
_register("fortschreitend", Progressive, ProgressiveConfig, T(
    "Erst kleine Modelle trainieren, dann zum eingestellten Modell wachsen (Gewichte werden geerbt).",
    "Spart Rechenzeit gegenüber dem großen Modell von Anfang an.", "Große Modelle, knappe Rechenzeit."),
    Level.ADVANCED)
_register("feinabstimmung", FineTune, FineTuneConfig, T(
    "Gewichte aus einem gespeicherten Projekt übernehmen und vorsichtig weitertrainieren.",
    "Vorwissen nutzen statt von vorn zu lernen.", "Ähnliche Aufgabe schon gelöst, wenig neue Daten."))
_register("halbueberwacht", SemiSupervised, SemiSupervisedConfig, T(
    "Normal trainieren, dann unbeschriftete Daten mit sicheren Vorhersagen dazunehmen (Self-Training).",
    "Nutzt Daten ohne Labels.", "Wenige Labels, viele unbeschriftete Beispiele."), Level.ADVANCED)
_register("foederiert", Federated, NoArgs, T(
    "Föderiertes Lernen mit simulierten Teilnehmern (Einstellungen: workflow.federated).",
    "Daten bleiben bei den Teilnehmern; nur Gewichte werden gemittelt.", "Verteilte, private Daten."),
    Level.ADVANCED)
_register("destillation", Distill, DistillProcedureConfig, T(
    "Erst einen größeren Lehrer trainieren (oder laden), dann dieses Modell von ihm lernen lassen.",
    "Kleine Modelle werden besser als allein trainiert.", "Kleines Zielmodell für Geräte."), Level.ADVANCED)


def build_procedure(training_cfg: Any) -> Procedure:
    spec = getattr(training_cfg, "procedure", None)
    return spec.build() if spec is not None else Procedure()


__all__ = ["PROCEDURES", "Procedure", "build_procedure", "head_prefix", "temporary_settings", "total_steps"]
