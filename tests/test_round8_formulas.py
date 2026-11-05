"""Runde 8 – Formel-Bausteine: eigene Aktivierungen, Verluste, Zeitpläne, Metriken, Initialisierungen, Tensor-Funktionen
und Zusammenführungen als sicher ausgewerteter Formeltext (kein eval)."""

import math

import pytest
import torch
from torch import nn

from ki_baukasten import ConfigError, Project
from ki_baukasten.core.formula import compile_formula, parse_learnables
from ki_baukasten.core.registry import registry

LEISE = {"training.callbacks": [], "training.verbose": False, "deployment.show_after_training": False,
         "training.logging.backends": [], "training.max_steps": 6}


# ================================================================================================ Formelsprache
@pytest.mark.parametrize("bad", [
    "__import__('os').system('echo x')", "x.__class__", "x[0]", "lambda: 1", "'text'", "open('datei')",
    "[x for x in y]", "x.real", "globals()", "sin", "max(x)", "f(x, y=1)", "x ** ", "",
])
def test_unsafe_or_broken_formulas_are_rejected(bad):
    with pytest.raises(ConfigError):
        compile_formula(bad, ["x"])


def test_formula_semantics():
    x = torch.tensor([-2.0, -0.5, 0.5, 2.0])
    assert torch.equal(compile_formula("x if x > 0 else 0", ["x"])(x=x), torch.relu(x))
    assert torch.equal(compile_formula("-1 < x < 1", ["x"])(x=x), torch.tensor([0.0, 1.0, 1.0, 0.0]))
    assert torch.equal(compile_formula("x < 0 or x > 1", ["x"])(x=x), torch.tensor([1.0, 1.0, 0.0, 1.0]))
    assert torch.equal(compile_formula("not x > 0", ["x"])(x=x), torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert compile_formula("clamp(step / 10, 0, 1)", ["step"]).scalar(step=25) == 1.0
    assert compile_formula("1 / step", ["step"]).scalar(step=0) == math.inf          # kein ZeroDivisionError
    assert compile_formula("2 * pi", []).scalar() == pytest.approx(2 * math.pi)
    assert parse_learnables("a=1, b=-0.5") == {"a": 1.0, "b": -0.5}
    with pytest.raises(ConfigError):
        parse_learnables("a=eins")


# ================================================================================================ Bausteine
def test_formula_activation_with_learnable_per_neuron_constants():
    act = registry("activation").build({"name": "formel", "expression": "a * sin(b * x)", "learnable": "a=1, b=2",
                                        "per_neuron": 4})
    assert {n for n, _ in act.named_parameters()} == {"consts.a", "consts.b"} and act.consts["a"].shape == (4,)
    x = torch.randn(3, 4)
    assert torch.allclose(act(x), torch.sin(2 * x))
    act(x).sum().backward()
    assert act.consts["b"].grad is not None and act.consts["b"].grad.shape == (4,)  # jedes Neuron lernt eigenes b


def test_formula_loss_matches_builtin_losses():
    ce = registry("loss").build({"name": "formel", "expression": "-logp"})
    logits, y = torch.randn(10, 5), torch.randint(0, 5, (10,))
    assert torch.allclose(ce(logits, y), nn.functional.cross_entropy(logits, y))
    seg, ys = torch.randn(2, 3, 4, 4), torch.randint(0, 3, (2, 4, 4))
    assert torch.allclose(ce(seg, ys), nn.functional.cross_entropy(seg, ys), atol=1e-6)
    focal = registry("loss").build({"name": "formel", "expression": "-(1 - prob) ** 2 * logp"})
    lp = logits.log_softmax(-1).gather(1, y[:, None]).squeeze(1)
    assert torch.allclose(focal(logits, y), (-(1 - lp.exp()) ** 2 * lp).mean())
    mse = registry("loss").build({"name": "formel", "expression": "error ** 2", "reduction": "summe"})
    p, t = torch.randn(6, 1), torch.randn(6)
    assert torch.allclose(mse(p, t), ((p.squeeze(1) - t) ** 2).sum())
    wrong = registry("loss").build({"name": "formel", "expression": "-logp"})
    with pytest.raises(ConfigError, match="Regression"):
        wrong(torch.randn(4, 1), torch.randn(4))


def test_formula_scheduler_metric_init_tensor_and_merge():
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    sch = registry("scheduler").build({"name": "formel", "expression": "1 - progress"}, opt, 4)
    lrs = []
    for _ in range(4):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    assert lrs == pytest.approx([1.0, 0.75, 0.5, 0.25])
    with pytest.raises(ConfigError, match="Schritt 0"):
        registry("scheduler").build({"name": "formel", "expression": "1 / step"}, opt, 4)
    metric = registry("metric").build({"name": "formel", "expression": "mean(abs(error) < 0.5)"})
    assert metric(torch.tensor([0.1, 1.0, 0.3]), torch.tensor([0.0, 0.0, 0.0])) == pytest.approx(2 / 3)
    w = torch.empty(3, 3)
    registry("initializer").build({"name": "formel", "expression": "i * 10 + j"}, w)
    assert torch.equal(w, torch.tensor([[0.0, 1, 2], [10, 11, 12], [20, 21, 22]]))
    fn = registry("tensor_function").build({"name": "formel", "expression": "w * (abs(w) > 0.5)"})
    assert torch.equal(fn(torch.tensor([0.2, -0.9, 0.7])), torch.tensor([0.0, -0.9, 0.7]))
    merge = registry("merge").build({"name": "formel", "expression": "0.25 * a + 0.75 * b"}, [(2,), (2,)])
    assert torch.allclose(merge(torch.ones(1, 2), torch.zeros(1, 2)), torch.full((1, 2), 0.25))
    with pytest.raises(ConfigError, match="nur 1 Eingänge"):
        merge(torch.ones(1, 2))


# ================================================================================================ im Projekt
def test_project_trains_saves_loads_and_exports_with_formula_parts(tmp_path):
    p = Project.from_preset("tabellen_klassifikation", **LEISE, **{
        "model.layer.activation": {"name": "formel", "expression": "x * sigmoid(a * x)", "learnable": "a=1.5"},
        "training.losses": [{"name": "formel", "expression": "-(1 - prob) ** 2 * logp"}],
        "training.scheduler": {"name": "formel", "expression": "min(1, (step + 1) / 3) * (1 - 0.5 * progress)"},
        "training.metrics": ["accuracy", {"name": "formel", "expression": "1 - mean(correct)"}],
        "tensor_rules": [{"module_type": "Linear", "param_kind": "weight", "scope": "nur_einer", "pick": "0",
                          "op": {"name": "init", "initializer": {"name": "formel",
                                                                 "expression": "normal * sqrt(2 / fan_in)"}}}]})
    hist = [r for r in p.train() if "loss" in r]
    assert hist and all(math.isfinite(r["loss"]) for r in hist)
    assert any(k.endswith("formel") for k in p.history[-1])                    # eigene Kennzahl wird gemessen
    x = p.data().train["inputs"][:4]
    out = p.predict(x)
    target = p.save(tmp_path / "formel_projekt")
    q = Project.load(target)
    assert torch.allclose(q.predict(x), out, atol=1e-6)                         # gleiche Ausgabe nach dem Laden
    act = next(m for m in q.model.modules() if type(m).__name__ == "FormulaActivation")
    assert act.consts["a"].item() != 1.5                                         # die Konstante hat gelernt
    exported = p.export(tmp_path / "formel.pt2", "export")
    assert exported


def test_formula_errors_surface_when_setting():
    p = Project.from_preset("tabellen_klassifikation", **LEISE)
    with pytest.raises(ConfigError, match="sigmod"):
        p.set("model.layer.activation", {"name": "formel", "expression": "x * sigmod(x)"})
    p.set("model.layer.activation", {"name": "formel", "expression": "x * sigmoid(k * x)"})   # k fehlt als Konstante
    with pytest.raises(ConfigError, match="Unbekannter Name 'k'"):
        p.build()


def test_several_formula_metrics_keep_their_own_names():
    p = Project.from_preset("tabellen_klassifikation", **LEISE, **{"training.metrics": [
        {"name": "formel", "expression": "1 - mean(correct)", "label": "fehlerrate"},
        {"name": "formel", "expression": "mean(entropy)", "label": "unsicherheit"}]})
    p.train()
    last = p.history[-1]
    assert "val_fehlerrate" in last and "val_unsicherheit" in last and last["val_fehlerrate"] != last["val_unsicherheit"]
    with pytest.raises(ConfigError):
        p.set("training.metrics", [{"name": "formel", "label": "mit leerzeichen"}])
