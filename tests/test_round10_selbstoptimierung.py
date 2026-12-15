"""Runde 10 – alles einstellbar, selbstoptimierend, auswählbar:

Regler (``training.autopilot``) · Trainingsarten (``training.procedure``) · Bewertungsarten (``evaluation`` +
``Project.assess``) · Umsetzung (``execution``) · Suchraum-Faktoren (``workflow.search.space_*``) · neue Regeln
KB-310…314 · leichte CI (schwere Tests nur auf Wunsch)."""

import pathlib

import pytest
import torch

from ki_baukasten import ConfigError, IncompatibleSettingsError, Project
from ki_baukasten.analysis.stats import t_interval, t_quantile
from ki_baukasten.core.registry import registry
from ki_baukasten.core.rules import check_rules, rules_catalog
from ki_baukasten.inference.runtime import ExecutionRuntime
from ki_baukasten.training.autopilot import RECOMMENDED, dropout_modules
from ki_baukasten.training.data_utils import as_tensor_dict
from ki_baukasten.workflow.space import _int_dim

ROOT = pathlib.Path(__file__).resolve().parents[1]


def P(steps: int = 40, **settings) -> Project:
    """Kleines, leises Tabellen-Projekt."""
    p = Project.from_preset("tabellen_klassifikation")
    for key, value in {"training.verbose": False, "training.max_steps": steps, "training.callbacks": [],
                       "deployment.show_after_training": False, "training.logging.backends": [],
                       **settings}.items():
        p.set(key, value)
    return p


def _by(result, controller):
    return [a for a in result.adjustments if a["controller"] == controller]


# ================================================================================================ Statistik
def test_t_quantiles_match_the_tables():
    for df, expected in ((1, 12.7062), (4, 2.7764), (10, 2.2281), (29, 2.0452)):
        assert t_quantile(0.975, df) == pytest.approx(expected, abs=2e-4)
    lo, hi = t_interval([1.0, 2.0, 3.0], 0.95)
    assert lo < 2.0 < hi and (lo + hi) / 2 == pytest.approx(2.0)
    assert hi - 2.0 == pytest.approx(4.3027 * 1.0 / 3 ** 0.5, rel=1e-3)         # s = 1, n = 3, df = 2


# ================================================================================================ Regler
def test_every_controller_is_registered_and_described():
    reg = registry("controller")
    names = set(reg.names())
    assert {"lr_plateau", "lr_hypergradient", "auto_clip", "regularization_adapt", "batch_growth", "loss_balance",
            "nan_backoff", "stop_hopeless"} <= names
    assert set(RECOMMENDED) <= names
    for n in names:
        entry = reg.get(n)
        assert entry.tooltip is not None and entry.config_cls.params()


def test_lr_plateau_and_auto_clip_adjust_only_the_running_training():
    p = P(80, **{"training.eval_every_steps": 10, "training.autopilot.controllers": [
        {"name": "lr_plateau", "args": {"patience": 1, "threshold": 0.9, "cooldown": 0}},
        {"name": "auto_clip", "args": {"warmup_steps": 5, "update_every": 5, "report_change": 0.0}}]})
    lr0 = p.config.training.optimizer.args.lr
    r = p.train()
    plateau, clip = _by(r, "lr_plateau"), _by(r, "auto_clip")
    assert plateau and clip
    assert set(plateau[0]) >= {"step", "controller", "setting", "old", "new", "reason"}
    assert plateau[0]["new"] < plateau[0]["old"]                                 # Lernrate gesenkt
    assert 0 < p.trainer.live["lr_scale"] < 1 and "max_norm" in p.trainer.live
    assert p.config.training.optimizer.args.lr == lr0                            # Konfiguration bleibt unverändert
    assert "Autopilot" in r.summary() and r.as_dict()["adjustments"] == r.adjustments


def test_nan_backoff_lowers_and_restores_the_learning_rate():
    p = P(40, **{"training.nan_policy": "skip", "training.autopilot.controllers": [
        {"name": "nan_backoff", "args": {"recover_steps": 8}}]})
    p.build()
    calls = {"n": 0}
    forward = p.model.forward

    def poisoned(*args, **kwargs):
        calls["n"] += 1
        out = forward(*args, **kwargs)
        return out * float("nan") if calls["n"] in (5, 6) else out

    p.model.forward = poisoned
    r = p.train()
    steps = _by(r, "nan_backoff")
    assert r.nan_steps_skipped >= 1 and len(steps) >= 2
    assert steps[0]["new"] == pytest.approx(steps[0]["old"] * 0.5)              # gesenkt …
    assert steps[-1]["new"] > steps[-1]["old"]                                   # … und wieder angehoben


def test_stop_hopeless_and_batch_growth_without_validation():
    p = P(300, **{"training.validation_split": 0.0, "training.optimizer.lr": 1e-7, "training.autopilot.controllers": [
        {"name": "batch_growth", "args": {"patience": 1, "check_every_steps": 20}},
        {"name": "stop_hopeless", "args": {"check_step": 100}}]})
    r = p.train()
    assert r.stopped_by == "autopilot" and r.steps < 300
    growth = _by(r, "batch_growth")
    assert growth and growth[0]["new"] > growth[0]["old"]
    assert "Trainingsverlust" in growth[0]["reason"]


def test_loss_balance_and_regularization_leave_the_configuration_alone():
    p = P(60, **{"training.losses": [{"name": "cross_entropy", "args": {"weight": 1.0}},
                                     {"name": "focal", "args": {"weight": 5.0}}],
                 "training.autopilot.controllers": [{"name": "loss_balance", "args": {"every": 10}}]})
    r = p.train()
    assert _by(r, "loss_balance")
    assert [s.args.weight for s in p.config.training.losses] == [1.0, 5.0]

    q = P(60, **{"training.eval_every_steps": 10, "training.autopilot.controllers": [
        {"name": "regularization_adapt", "args": {"high_gap": 0.0, "low_gap": 0.0, "cooldown": 0}}]})
    q.build()
    before = [m.p for m in dropout_modules(q.model)]
    r = q.train()
    assert _by(r, "regularization_adapt")
    assert [m.p for m in dropout_modules(q.model)] == before                    # nach dem Training zurückgesetzt


def test_autopilot_technique_switches_recommended_controllers():
    p = P()
    p.enable("autopilot")
    assert [s.name for s in p.config.training.autopilot.controllers] == list(RECOMMENDED)
    p.enable("regler_hypergradient")
    assert "lr_hypergradient" in [s.name for s in p.config.training.autopilot.controllers]
    p.disable("regler_hypergradient")
    p.disable("autopilot")
    assert list(p.config.training.autopilot.controllers) == []
    keys = {r.technique.key for r in p.techniques(category="selbstoptimierung")}
    assert {"autopilot", "regler_lernrate_plateau", "regler_auto_clip", "regler_frueh_stoppen"} <= keys


def test_controller_state_survives_a_checkpoint(tmp_path):
    def project(steps):
        return P(steps, **{"training.eval_every_steps": 5, "training.callbacks": [
            {"name": "checkpoint", "directory": str(tmp_path), "every_n_steps": 10}],
            "training.autopilot.controllers": [{"name": "lr_plateau", "args": {"patience": 1, "threshold": 0.9,
                                                                                 "cooldown": 0}}]})

    first = project(20)
    first.train()
    scale = first.trainer.live.get("lr_scale")
    assert scale is not None and scale < 1
    second = project(30)
    second.set("training.resume_from", "auto")
    second.train()
    assert second.trainer.global_step == 30
    kept = [a for a in first.trainer.adjustments if a["step"] < 20]             # Stand des Checkpoints (Schritt 20)
    assert kept and second.trainer.adjustments[:len(kept)] == kept
    later = second.trainer.adjustments[len(kept):]
    assert later and later[0]["step"] > 20 and later[0]["old"] == pytest.approx(kept[-1]["new"])  # Basis wiederhergestellt
    assert second.trainer.live["lr_scale"] < 1


# ================================================================================================ Trainingsarten
def test_procedures_are_selectable_and_documented():
    names = set(registry("procedure").names())
    assert {"standard", "selbstoptimierend", "mehrfach", "fortschreitend", "feinabstimmung", "halbueberwacht",
            "foederiert", "destillation"} <= names


def test_multi_start_keeps_the_best_run_and_restores_the_seed():
    p = P(30, **{"training.procedure": {"name": "mehrfach", "args": {"runs": 2}}})
    seed = p.config.training.seed
    r = p.train()
    assert r.procedure["name"] == "mehrfach" and len(r.procedure["laeufe"]) == 2
    assert p.config.training.seed == seed and p.last_result is r


def test_self_optimizing_procedure_uses_the_recommended_controllers():
    p = P(30, **{"training.procedure": "selbstoptimierend"})
    r = p.train()
    assert r.procedure["aktive_regler"] == list(RECOMMENDED)
    assert list(p.config.training.autopilot.controllers) == []                  # nichts dauerhaft verstellt


def test_progressive_training_grows_and_inherits():
    p = P(80, **{"training.procedure": {"name": "fortschreitend", "args": {"stages": 2}}})
    r = p.train()
    stages = r.procedure["stufen"]
    assert len(stages) == 2 and stages[0]["parameter"] < stages[-1]["parameter"]
    assert stages[-1]["parameter"] == sum(q.numel() for q in p.model.parameters())


def test_fine_tuning_restores_learning_rate_and_frozen_layers(tmp_path):
    base = P(30)
    base.train()
    base.save(tmp_path / "basis")
    p = P(20, **{"training.procedure": {"name": "feinabstimmung", "args": {"source": str(tmp_path / "basis"),
                                                                          "freeze": "rumpf"}}})
    lr0 = p.config.training.optimizer.args.lr
    r = p.train()
    assert r.procedure["eingefroren"] > 0 and r.procedure["lernrate"] == pytest.approx(lr0 * 0.1)
    assert p.config.training.optimizer.args.lr == lr0
    assert all(q.requires_grad for q in p.model.parameters())


def test_distillation_procedure_trains_a_teacher_and_restores_the_paradigm():
    p = P(30, **{"training.procedure": {"name": "destillation", "args": {"teacher_steps": 30}}})
    paradigm = p.config.training.paradigm.name
    r = p.train()
    assert r.procedure["lehrer"]["parameter"] > sum(q.numel() for q in p.model.parameters())
    assert p.config.training.paradigm.name == paradigm


def test_semi_supervised_and_federated_procedures():
    p = P(30, **{"training.procedure": {"name": "halbueberwacht", "args": {"threshold": 0.5}}})
    with pytest.raises(ConfigError):
        p.train()                                                                # ohne unbeschriftete Daten
    unlabeled = as_tensor_dict(p.data().train)["inputs"][:48]
    r = p.train(unlabeled_data=unlabeled)
    assert r.procedure["name"] == "halbueberwacht" and "runden" in r.procedure

    f = P(10, **{"training.procedure": "foederiert", "workflow.federated.clients": 2,
                 "workflow.federated.rounds": 2, "workflow.federated.local_steps": 3})
    with pytest.raises(ConfigError):
        f.train(train_data=as_tensor_dict(f.data().train))
    r = f.train()
    assert r.procedure["name"] == "foederiert" and r.params > 0


def test_fine_tuning_without_source_fails_before_building():
    p = P(5, **{"training.procedure": "feinabstimmung"})
    with pytest.raises(IncompatibleSettingsError) as err:
        p.train()
    assert "KB-310" in str(err.value) and p.model is None


# ================================================================================================ Bewertung
def test_assessment_methods_and_reports():
    p = P(60, **{"training.test_split": 0.2})
    p.train()
    a = p.assess()                                                               # auto: Testmenge + Bootstrap
    assert a.method == "auto" and a.data == "test" and a.primary in a.metrics
    lo, hi = a.ci[a.primary]
    assert lo <= a.value <= hi and a.n > 0
    v = p.assess("validierung", reports=["basis", "kalibrierung", "groesse", "latenz"], bootstrap_samples=50)
    assert {"kalibrierung", "groesse", "latenz"} <= set(v.reports)
    assert v.reports["groesse"] and v.reports["latenz"]["ms_je_batch"] > 0
    assert "Bewertung" in v.summary() or v.method in v.summary()
    assert p.config.evaluation.method == "auto"                                 # Überschreibungen nur für diesen Aufruf


def test_cross_validated_assessment_has_folds_and_intervals():
    p = P(20)
    a = p.assess("kreuzvalidierung", folds=2, steps_per_fold=15, metrics=["accuracy"])
    assert len(a.folds) == 2 and set(a.metrics) >= {"accuracy"} or any("accuracy" in k for k in a.metrics)
    key = next(k for k in a.metrics if "accuracy" in k)
    lo, hi = a.ci[key]
    assert lo <= a.metrics[key] <= hi and a.std[key] >= 0
    assert set(a.as_dict()) >= {"method", "metrics", "ci", "folds"}


def test_unknown_assessment_method_is_rejected():
    p = P(5)
    with pytest.raises(ConfigError):
        p.assess("raten")


# ================================================================================================ Umsetzung
@pytest.mark.parametrize("backend", ["exportiert", "torchscript", "quantisiert"])
def test_execution_backends_match_direct_execution(backend):
    p = P(30)
    p.train()
    x = as_tensor_dict(p.data().train)["inputs"][:32]
    ref = p.predict(x)
    model = p.model
    p.set("execution.backend", backend)
    assert p.model is model                                                      # Umsetzung lässt das Modell stehen
    out = p.predict(x)
    limit = 0.05 if backend == "quantisiert" else 1e-4
    assert (out - ref).abs().max() <= limit and p._execution.failed is None
    assert tuple(p.predict(x[:5]).shape) == (5, ref.shape[1])                   # andere Batchgröße
    assert torch.allclose(p.predict_proba(x[:7]).sum(-1), torch.ones(7), atol=1e-3)


@pytest.mark.slow
def test_compiled_execution_matches_direct_execution():
    p = P(20)
    p.train()
    x = as_tensor_dict(p.data().train)["inputs"][:32]
    ref = p.predict(x)
    p.set("execution.backend", "kompiliert")
    assert (p.predict(x) - ref).abs().max() <= 1e-4 and p._execution.failed is None


def test_execution_fallback_precision_threads_and_chunks(monkeypatch):
    p = P(20)
    p.train()
    x = as_tensor_dict(p.data().train)["inputs"][:40]
    ref = p.predict(x)

    def broken(self, project, model, example):
        raise RuntimeError("geht nicht")

    monkeypatch.setattr(ExecutionRuntime, "_build", broken)
    p.set("execution.backend", "torchscript")
    assert torch.equal(p.predict(x), ref) and "geht nicht" in p._execution.failed   # Rückfall mit Hinweis
    assert any("Umsetzung 'torchscript' nicht möglich" in n for n in p.notes)
    p.set("execution.fallback", False)
    p.set("execution.quant_format", "int4")                                     # neuer Schlüssel → neuer Versuch
    with pytest.raises(RuntimeError, match="fehlgeschlagen"):
        p.predict(x)
    monkeypatch.undo()
    p.set("execution.backend", "eager")
    threads = torch.get_num_threads()
    p.set("execution.threads", 1)
    p.set("execution.batch_size", 16)
    assert torch.allclose(p.predict(x), ref, atol=1e-6) and torch.get_num_threads() == threads
    p.set("execution.precision", "bfloat16")
    assert (p.predict(x).float() - ref).abs().max() < 0.1


# ================================================================================================ Suchraum, Ergebnis
def test_search_space_factors_are_settings():
    assert _int_dim(3, None, None) == [1, 3, 6] and _int_dim(64, None, None) == [32, 64, 128]   # Standard wie bisher
    p = P()
    default = p.search_space()
    assert default["training.optimizer.lr"]["max"] == pytest.approx(default["training.optimizer.lr"]["min"] * 100,
                                                                     rel=1e-3)
    p.set("workflow.search.space_range_factor", 3.0)
    p.set("workflow.search.space_include", ["training.optimizer"])
    narrow = p.search_space()
    assert narrow and all(k.startswith("training.optimizer") for k in narrow)
    assert narrow["training.optimizer.lr"]["max"] == pytest.approx(narrow["training.optimizer.lr"]["min"] * 9,
                                                                   rel=1e-2)
    wide = p.search_space(include=["model"], int_factor=4)
    assert [32, 32, 16] in wide["model.hidden_dims"]
    with pytest.raises(TypeError):
        p.search_space(faktor=2)
    with pytest.raises(Exception):
        p.set("workflow.search.space_int_factor", 1.0)                          # muss größer als 1 sein


def test_macs_measurement_limit_is_a_setting():
    p = P(5)
    assert p.train().macs_per_sample
    p.set("training.result_macs_max_params", 0)
    assert p.train().macs_per_sample is None


# ================================================================================================ Regeln
def test_new_rules_are_listed_and_triggered():
    codes = {r.code for r in rules_catalog()}
    assert {"KB-310", "KB-311", "KB-312", "KB-313", "KB-314"} <= codes
    p = P(**{"training.procedure": "selbstoptimierend", "training.scheduler": "plateau"})
    assert "KB-311" in {i.code for i in check_rules(p.config)}
    p.set("training.procedure.controllers", [])
    assert "KB-312" in {i.code for i in check_rules(p.config)}
    q = P(**{"training.autopilot.controllers": [{"name": "loss_balance"}], "inference.uncertainty": "mc_dropout",
             "execution.backend": "exportiert"})
    assert {"KB-313", "KB-314"} <= {i.code for i in check_rules(q.config)}


# ================================================================================================ leichte CI
def test_ci_runs_heavy_jobs_only_on_request():
    yaml = pytest.importorskip("yaml")
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8"))
    triggers = wf.get("on", wf.get(True))                                        # YAML 1.1: "on" → True
    assert "workflow_dispatch" in triggers and "schedule" not in triggers
    assert triggers["pull_request"].get("paths") and triggers["push"].get("paths")
    jobs = wf["jobs"]
    for name, job in jobs.items():
        assert job.get("timeout-minutes", 999) <= 30, name
        if name != "pruefen":
            assert "workflow_dispatch" in str(job.get("if", "")), name          # schwere Jobs nur auf Wunsch
    steps = " ".join(str(s.get("run", "")) for s in jobs["pruefen"]["steps"])
    assert 'not slow' in steps and "--cov" not in steps
