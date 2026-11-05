"""Erweiterte Suche: TPE, CMA-ES, Successive Halving/Hyperband, NSGA-II, Inselmodell, MAP-Elites, Journal, Statistik, PBT."""

import json
import math
import random
from types import SimpleNamespace

import pytest
import torch

from ki_baukasten import Project
from ki_baukasten.core import ConfigError
from ki_baukasten.workflow import search as S
from ki_baukasten.workflow import search_extra as X


def _dims(n=4):
    return S.parse_space({f"p{i}": {"min": 0.0, "max": 1.0} for i in range(n)})


def _settings(**over):
    base = dict(trials=24, population=6, generations=4, steps_per_trial=27, eta=3, min_steps=None, seed=0, mode="min",
                islands=3, migration_interval=2, descriptors=[], bins=4, finalists=0, repeats=3, objectives=[])
    base.update(over)
    return SimpleNamespace(**base)


class Harness:
    """Ersetzt das Training durch eine bekannte Funktion – so lässt sich prüfen, ob die Verfahren wirklich optimieren."""

    def __init__(self, fn, objectives=()):
        self.fn, self.calls, self.objectives = fn, [], list(objectives)
        self.result = S.SearchResult("test", "f", "min", full_steps=27, objectives=list(objectives))

    def evaluate(self, units, generation, steps=None, seed=None):
        score = self.fn(units)
        obj = {}
        if self.objectives:
            obj = {"f1": units[0], "f2": 1.0 - units[0] + 0.3 * sum((u - 0.5) ** 2 for u in units[1:])}
        t = S.Trial({f"p{i}": u for i, u in enumerate(units)}, score, {}, generation, steps=steps or 27, seed=seed or 0, objectives=obj)
        self.calls.append((list(units), steps))
        self.result.trials.append(t)
        return t


def sphere(u):
    return sum((x - 0.7) ** 2 for x in u)


def _run(fn, runner, s, seed=0, objectives=()):
    h = Harness(fn, objectives)
    runner(_dims(), s, random.Random(seed), h.evaluate, [0.5] * 4, h.result, lambda *_: None)
    return h


# ================================================================================================ Verfahren
def test_tpe_beats_random_on_a_smooth_problem():
    tpe, rnd = [], []
    for seed in range(6):
        h = _run(sphere, X.run_tpe, _settings(trials=40), seed)
        tpe.append(min(t.score for t in h.result.trials))
        r = random.Random(seed + 100)
        rnd.append(min(sphere([r.random() for _ in range(4)]) for _ in range(40)))
    assert sum(tpe) / 6 < sum(rnd) / 6 * 0.7, (tpe, rnd)


def test_tpe_handles_categories_and_failed_trials():
    dims = S.parse_space({"a": ["x", "y", "z"], "b": {"min": 0.0, "max": 1.0}})

    def fn(u):
        if u[1] > 0.95:
            return math.inf                                           # fehlgeschlagene Versuche
        return (0.0 if int(u[0] * 3) == 1 else 1.0) + (u[1] - 0.3) ** 2

    h = Harness(fn)
    X.run_tpe(dims, _settings(trials=45), random.Random(3), h.evaluate, [0.5, 0.5], h.result, lambda *_: None)
    late = h.result.trials[-15:]
    # nach der Startphase sollte TPE die Kategorie „y“ (Index 1) deutlich bevorzugen
    assert sum(1 for t in late if int(t.params["p0"] * 3) == 1) >= 9
    assert min(t.score for t in h.result.trials) < 0.1


def test_cmaes_converges_and_ignores_infinite_scores():
    h = _run(sphere, X.run_cmaes, _settings(population=8, generations=14, trials=999), seed=1)
    assert min(t.score for t in h.result.trials) < 0.02
    flaky = lambda u: math.inf if u[0] < 0.1 else sphere(u)               # noqa: E731
    h2 = _run(flaky, X.run_cmaes, _settings(population=8, generations=8, trials=999), seed=2)
    assert min(t.score for t in h2.result.trials) < 0.08
    assert all(0.0 <= v <= 1.0 for u, _ in h2.calls for v in u)


def test_successive_halving_budgets_and_promotion():
    s = _settings(trials=9, steps_per_trial=27, eta=3, min_steps=3)
    h = _run(sphere, X.run_asha, s, seed=4)
    budgets = [st for _, st in h.calls]
    assert budgets.count(3) == 9 and budgets.count(9) == 3 and budgets.count(27) == 1       # 9 → 3 → 1
    first = {tuple(u): sphere(u) for u, st in h.calls if st == 3}
    promoted = {tuple(u) for u, st in h.calls if st == 9}
    assert promoted == set(sorted(first, key=first.get)[:3])                                  # genau die Besten kommen weiter
    assert h.result.best.steps == 27                                                          # Sieger zählt nur mit vollem Budget
    assert h.result.best.score == min(t.score for t in h.result.trials if t.steps == 27)


def test_hyperband_runs_all_brackets():
    s = _settings(trials=27, steps_per_trial=27, eta=3, min_steps=1)
    h = _run(sphere, X.run_hyperband, s, seed=5)
    budgets = sorted({st for _, st in h.calls})
    assert budgets == [1, 3, 9, 27]
    assert [st for _, st in h.calls].count(27) >= 3                                           # jeder Lauf endet auf voller Stufe


def test_pareto_helpers_are_correct():
    objs = [[1.0, 5.0], [2.0, 3.0], [3.0, 1.0], [3.0, 4.0], [2.5, 3.5], [4.0, 6.0]]
    fronts = X.non_dominated_sort(objs)
    assert sorted(fronts[0]) == [0, 1, 2]
    assert fronts[1] == [4] and fronts[2] == [3] and fronts[3] == [5]                 # 4 wird nur von 1 geschlagen, 3 zusätzlich von 4
    assert X.dominates([1, 1], [2, 2]) and not X.dominates([1, 3], [2, 2]) and not X.dominates([1, 1], [1, 1])
    cd = X.crowding_distance(objs, fronts[0])
    assert cd[0] == cd[2] == math.inf and math.isfinite(cd[1])


def test_nsga2_builds_a_pareto_front():
    h = _run(sphere, X.run_nsga2, _settings(population=10, generations=8), seed=6, objectives=["f1", "f2"])
    res = h.result
    assert len(res.trials) == 10 * 8
    front = res.pareto
    assert len(front) >= 4
    f1 = sorted(t.objectives["f1"] for t in front)
    assert f1[-1] - f1[0] > 0.4                                              # die Front deckt einen großen Bereich ab
    for a in front:
        assert not any(X.dominates([b.objectives["f1"], b.objectives["f2"]], [a.objectives["f1"], a.objectives["f2"]]) for b in front)


def test_island_model_migrates_and_improves():
    msgs = []
    h = Harness(sphere)
    X.run_island(_dims(), _settings(population=5, generations=5, islands=3, migration_interval=2), random.Random(7),
                 h.evaluate, [0.5] * 4, h.result, msgs.append)
    assert len(h.result.trials) == 3 * 5 + 4 * 3 * 4                                           # Start je Insel + Nachkommen (ohne Elite)
    assert min(t.score for t in h.result.trials) < 0.08
    assert any("Austausch" in m for m in msgs)


def test_map_elites_keeps_the_best_per_cell():
    h = Harness(sphere)
    X.run_map_elites(_dims(), _settings(trials=60, population=6, bins=4, descriptors=["p0", "p1"]), random.Random(8),
                     h.evaluate, [0.5] * 4, h.result, lambda *_: None)
    archive = h.result.archive
    assert 4 <= len(archive) <= 16 and h.result.archive_axes == ["p0", "p1"]
    for (i, j), (score, u) in archive.items():
        assert (min(3, int(u[0] * 4)), min(3, int(u[1] * 4))) == (i, j)
        same_cell = [t.score for t in h.result.trials if (min(3, int(t.params["p0"] * 4)), min(3, int(t.params["p1"] * 4))) == (i, j)]
        assert score == min(same_cell)


def test_confidence_interval_matches_student_t():
    mean, sd, half = X.confidence_interval([1.0, 2.0, 3.0])
    assert mean == 2.0 and sd == 1.0 and abs(half - 4.30 / math.sqrt(3)) < 1e-9
    assert X.confidence_interval([5.0])[2] == math.inf


# ================================================================================================ Bewertung & Journal (echtes Training)
def _tab(**over):
    base = {"training.callbacks": [], "training.verbose": False, "deployment.show_after_training": False}
    base.update(over)
    return Project.from_preset("tabellen_klassifikation", **base)


SPACE = {"training.optimizer.lr": {"min": 1e-3, "max": 3e-2, "log": True}, "training.optimizer.weight_decay": [0.0, 0.1]}
FAST = dict(space=SPACE, trials=3, steps_per_trial=6, population=3, generations=2, apply_best=False)


@pytest.mark.parametrize("method", ["tpe", "cmaes", "asha", "hyperband", "nsga2", "island", "map_elites"])
def test_every_new_method_runs_on_a_real_project(method):
    p = _tab()
    kw = dict(FAST)
    if method in ("asha", "hyperband"):
        kw.update(trials=4, steps_per_trial=8, min_steps=2, eta=2)
    if method == "tpe":
        kw.update(trials=7)
    res = p.tune(method, **kw)
    assert res.trials and math.isfinite(res.best.score), str(res)
    assert method in str(res)
    if method == "nsga2":
        assert res.objectives == ["val_loss", "parameters"] and res.pareto
        assert all("parameters" in t.measures and t.objectives["parameters"] > 0 for t in res.trials)
    if method == "map_elites":
        assert res.archive
    if method in ("asha", "hyperband"):
        assert {t.steps for t in res.trials} >= {2, 8}
        assert res.best.steps == 8                                            # nur volle Budgets zählen für „best“


def test_journal_resume_does_not_recompute(tmp_path, monkeypatch):
    path = tmp_path / "suche.jsonl"
    p = _tab()
    first = p.tune("random", journal=str(path), **FAST)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["art"] == "start" and sum(1 for r in lines if r["art"] == "versuch") == 3
    assert all(r["params"] and r["steps"] == 6 and "sekunden" in r for r in lines if r["art"] == "versuch")
    # zweiter Aufruf: kein einziges Training mehr
    monkeypatch.setattr(S, "evaluate_params", lambda *a, **k: (_ for _ in ()).throw(AssertionError("neu gerechnet")))
    again = _tab().tune("random", journal=str(path), **FAST)
    assert [t.params for t in again.trials] == [t.params for t in first.trials]
    assert [t.score for t in again.trials] == [t.score for t in first.trials] and all(t.cached for t in again.trials)
    assert "aus Journal" in str(again)


def test_journal_continues_after_a_crash(tmp_path):
    path = tmp_path / "j.jsonl"
    _tab().tune("random", journal=str(path), **FAST)
    keep = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(keep[:3]) + "\n" + keep[3][:25], encoding="utf-8")        # nach 2 Versuchen abgestürzt, letzte Zeile halb
    res = _tab().tune("random", journal=str(path), **FAST)
    assert [t.cached for t in res.trials] == [True, True, False]
    assert sum(1 for line in path.read_text(encoding="utf-8").splitlines() if '"versuch"' in line) >= 3


def test_journal_without_resume_keeps_the_old_file(tmp_path):
    path = tmp_path / "j.jsonl"
    _tab().tune("random", journal=str(path), **FAST)
    old = path.read_text(encoding="utf-8")
    res = _tab().tune("random", journal=str(path), resume=False, **FAST)
    assert (tmp_path / "j.jsonl.alt").read_text(encoding="utf-8") == old and not any(t.cached for t in res.trials)


def test_missing_metric_is_reported_not_hidden():
    p = _tab()
    res = p.tune("random", metric="val_gibtsnicht", mode="min", **FAST)
    assert all(not math.isfinite(t.score) for t in res.trials)
    assert all("nicht gemessen" in (t.note or "") for t in res.trials) and "nicht gemessen" in str(res)
    with pytest.raises(ConfigError, match="nicht gemessen"):
        _tab().tune("random", metric="val_gibtsnicht", mode="min", strict_metric=True, **FAST)


def test_loss_metric_without_validation_falls_back_visibly():
    score, note = S._score_note({}, "val_loss", "min", [{"loss": 0.5}])
    assert score == 0.5 and "Trainingsverlust" in note                              # früher: stillschweigend
    with pytest.raises(ConfigError, match="Trainingsverlust"):
        S._score_note({}, "val_loss", "min", [{"loss": 0.5}], strict=True)
    score, note = S._score_note({}, "val_f1", "max", [{"loss": 0.5}])               # keine Metrik → nicht „loss“ unterschieben
    assert score == math.inf and "nicht gemessen" in note
    assert S._score_note({"val_f1": 0.8}, "val_f1", "max", [])[0] == -0.8           # max → Vorzeichen gedreht
    assert S._score_note({"val_loss": float("nan")}, "val_loss", "min", [])[0] == math.inf


def test_failed_trial_keeps_the_full_traceback(monkeypatch):
    from ki_baukasten.project import Project as P

    real = P.train

    def flaky(self, *a, **k):
        if self.config.training.optimizer.args.weight_decay == 0.1:
            raise RuntimeError("kaputte Kombination")
        return real(self, *a, **k)

    monkeypatch.setattr(P, "train", flaky)
    res = _tab().tune("grid", **dict(FAST, trials=6))
    failed = [t for t in res.trials if t.error]
    assert failed and all("Traceback" in t.error and "kaputte Kombination" in t.error for t in failed)
    assert all(math.isfinite(t.score) for t in res.trials if not t.error) and res.best.error is None
    assert "fehlgeschlagen" in str(res)


def test_trial_timeout_is_applied_and_reported():
    q = S._trial_project(_tab(), {}, 5, 0, timeout_s=30)
    assert q.config.training.max_minutes == 0.5
    res = _tab().tune("random", trial_timeout_s=1.0, **dict(FAST, trials=2, steps_per_trial=3000))
    assert all(t.seconds < 15 for t in res.trials)
    assert all("Zeitlimit" in (t.note or "") for t in res.trials)


def test_finalists_are_chosen_by_mean_over_seeds():
    p = _tab()
    res = p.tune("random", finalists=2, repeats=2, **dict(FAST, trials=4))
    done = [t for t in res.trials if t.mean is not None]
    assert len(done) == 2 and all(len(t.repeats) == 3 and t.std is not None and t.ci95 is not None for t in done)
    assert res.best is min(done, key=lambda t: t.mean) and "95 %" in str(res)


# ================================================================================================ PBT
def test_explore_changes_small_categorical_choices():
    dim = S.parse_space({"x": [0.0, 0.01, 0.1]})[0]
    rng = random.Random(0)
    seen = {S._explore(dim, 0.01, rng) for _ in range(60)}
    assert seen <= {0.0, 0.01, 0.1} and len(seen - {0.01}) >= 2                       # früher: blieb immer 0.01
    assert S._explore(S.parse_space({"x": [5]})[0], 5, rng) == 5


def test_apply_optimizer_hparams_scales_learning_rates_per_group():
    w1, w2 = torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([{"params": [w1], "lr": 0.01, "initial_lr": 0.01}, {"params": [w2], "lr": 0.001, "initial_lr": 0.001}],
                            weight_decay=0.0)
    trainer = SimpleNamespace(optimizers={"main": opt})
    S._apply_optimizer_hparams(trainer, {"training.optimizer.lr": 0.01, "training.optimizer.weight_decay": 0.0},
                               {"training.optimizer.lr": 0.02, "training.optimizer.weight_decay": 0.1})
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([0.02, 0.002])
    assert [g["initial_lr"] for g in opt.param_groups] == pytest.approx([0.02, 0.002])
    assert [g["weight_decay"] for g in opt.param_groups] == [0.1, 0.1]


def test_pbt_exploit_rescales_the_losers_running_learning_rate():
    """Regression: Bezug war die Lernrate des Siegers – der Verlierer lief danach mit falscher Lernrate weiter."""
    import random

    from ki_baukasten.workflow.search import _exploit_explore, parse_space

    tdims = parse_space({"training.optimizer.lr": {"min": 1e-3, "max": 3e-2, "log": True}})
    members = []
    for lr in (0.02, 0.002):
        q = _tab(**{"training.optimizer.lr": lr, "training.max_steps": 2})
        q.train(keep_trainer=True)
        members.append({"project": q, "params": {"training.optimizer.lr": lr}, "score": 0.0})
    winner, loser = members
    _exploit_explore(loser, winner, tdims, random.Random(0))
    new_lr = loser["params"]["training.optimizer.lr"]
    assert loser["project"].config.training.optimizer.args.lr == pytest.approx(new_lr)
    groups = loser["project"].trainer.optimizers["main"].param_groups
    assert all(g["initial_lr"] == pytest.approx(new_lr, rel=1e-6) for g in groups)


def test_pbt_members_keep_their_trainer_and_inherit_state():
    p = _tab(**{"training.ema.enabled": True})
    res = p.tune("pbt", space=SPACE, population=4, generations=3, steps_per_trial=5, apply_best=False)
    best = res.pbt_best
    trainer = best["project"].trainer
    assert trainer.global_step == 15                                           # drei Runden à 5 Schritte: ein Trainer, kein Neustart
    state = trainer.optimizers["main"].state
    assert state and all("exp_avg" in v for v in state.values())               # Adam-Zustand blieb über die Runden erhalten
    assert {t.generation for t in res.trials} == {0, 1, 2} and len(res.trials) == 12
    lr = best["project"].config.training.optimizer.args.lr
    groups = trainer.optimizers["main"].param_groups
    assert all(g["initial_lr"] == pytest.approx(lr, rel=1e-6) for g in groups)       # Konfiguration und laufender Optimierer stimmen überein
