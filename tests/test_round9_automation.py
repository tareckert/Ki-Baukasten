"""Runde 9 – Baukasten für automatische KI-Entwicklung (docs/VERBESSERUNGEN_KI_BAUKASTEN.md):

A1 Suchraum aus den Param-Metadaten · A2 vorab beschriebene Unverträglichkeiten mit Code und Pfad · A3 strukturiertes
Trainingsergebnis · A5 Daten aus Tensoren · B1 Gewichtsvererbung · C1 Formel-Optimierer/-Attention/-Normalisierung ·
C2 per_neuron='auto' · C4 neue Formelfunktionen."""

import math

import pytest
import torch
from torch import nn

from ki_baukasten import ConfigError, IncompatibleSettingsError, Project, TrainingError
from ki_baukasten.core import Choice, IntRange, Range, condition_holds
from ki_baukasten.core.formula import compile_formula
from ki_baukasten.core.registry import registry
from ki_baukasten.core.rules import check_rules, format_catalog, rules_catalog
from ki_baukasten.workflow.search import parse_space
from ki_baukasten.workflow.space import auto_space, describe_space

LEISE = {"training.callbacks": [], "training.verbose": False, "deployment.show_after_training": False,
         "training.logging.backends": [], "training.max_steps": 6}


# ================================================================================================ A1 Suchraum
def test_search_space_comes_from_the_settings_descriptions():
    p = Project.from_preset("tabellen_klassifikation", **LEISE)
    basic, advanced = p.search_space(), p.search_space(level="fortgeschritten")
    assert len(basic) > 4 and len(advanced) > len(basic)                      # früher fest 4 Einstellungen
    assert basic["training.optimizer.lr"]["log"] and "model.hidden_dims" in basic
    assert "training.seed" not in advanced and "model.input_dim" not in advanced   # Ablauf/Datengrößen nie
    assert not any(k.startswith("training.ema.") and k != "training.ema.enabled" for k in advanced)  # EMA aus → Feinheiten nicht
    only_model = p.search_space(level="advanced", groups=["struktur"])
    assert only_model and all(k.startswith("model.") for k in only_model)
    assert "Dimensionen" in describe_space(basic)
    for d in parse_space(advanced):                                          # jeder Raum ist gültig für die Suche
        p.config.copy().set(d.path, d.value(0.0))


def test_search_hints_conditions_and_component_alternatives():
    assert Choice(1, 2, 4).to_space() == [1, 2, 4] and Range(1e-4, 1e-1, log=True).to_space()["log"]
    assert IntRange(1, 8).to_space() == {"min": 1, "max": 8, "type": "int"}
    lm = Project.from_preset("sprachmodell_mini", **LEISE)
    space = lm.search_space(level="advanced", groups=["struktur"])
    assert space["model.block.mixer.num_heads"] == [1, 2, 4, 8, 16]         # Such-Hinweis der Einstellung
    assert condition_holds("model.input_type == 'tokens' and training.paradigm.name in ('causal_lm',)", lm.config)
    assert not condition_holds("_.lr > 1", lm.config, "training.optimizer")
    tab = Project.from_preset("tabellen_klassifikation", **LEISE)
    comp = auto_space(tab, level="advanced", components=True)
    assert "model" not in comp and "training.paradigm" not in comp            # Aufgabe bleibt fest
    opt = registry("optimizer")
    assert all({"lr", "weight_decay"} <= set(opt.get(n).config_cls.params()) for n in comp["training.optimizer"])


def test_validation_drops_values_that_break_on_their_own():
    lm = Project.from_preset("sprachmodell_mini", **LEISE)
    space = auto_space(lm, level="expert", components=True)
    assert "model.input_type" not in space and "model.architecture" not in space     # von den Daten festgelegt
    kernels = space.get("model.block.mixer.kernel", [])
    assert "formel" not in kernels


def test_tune_uses_the_automatic_space():
    p = Project.from_preset("tabellen_klassifikation", **LEISE)
    res = p.tune("random", trials=2, steps_per_trial=4, apply_best=False)
    assert len(res.trials) == 2 and len(res.trials[0].params) > 4
    res = p.tune("random", trials=1, steps_per_trial=4, apply_best=False, auto_space="basis")
    assert set(res.trials[0].params) <= {"training.optimizer.lr", "training.optimizer.weight_decay",
                                         "model.layer.dropout", "training.batch_size"}


# ================================================================================================ A2 Verträglichkeit
def test_presets_are_clean_and_known_conflicts_have_codes():
    for name in registry("preset").names():
        assert not check_rules(Project.from_preset(name).config), name
    p = Project.from_preset("sprachmodell_mini", **{"model.positional": "alibi", "model.block.mixer.kernel": "linear"})
    found = p.check()
    assert [i.code for i in found] == ["KB-220"] and found[0].path == "model.block.mixer.kernel"
    q = Project.from_preset("sprachmodell_mini", **{"model.input_type": "continuous"})
    issue = q.config.check_compat()[0]                                        # Trockenlauf direkt an der Konfiguration
    assert issue.code == "KB-203" and issue.auto_fix == {"model.input_type": "tokens"}


def test_merge_arity_is_checked_before_building():
    p = Project.from_preset("freies_netz", **LEISE)
    p.config.set("model.nodes.4.inputs", ["a_act", "b_act", "x"])            # 'gated' braucht genau 2
    with pytest.raises(IncompatibleSettingsError) as info:
        p.train()
    assert info.value.code == "KB-221" and info.value.paths == ["model.nodes.4.merge"] and p.model is None
    p.check(apply=True)
    assert p.config.get("model.nodes.4.merge").name == "concat" and not p.check()


def test_error_codes_on_basic_checks_and_catalog():
    p = Project.from_preset("tabellen_klassifikation")
    with pytest.raises(ConfigError) as info:
        p.set("model.layer.dropout", 2.0)
    assert info.value.code == "KB-003" and info.value.path and str(info.value).startswith("KB-003")
    with pytest.raises(ConfigError) as info:
        p.set("model.layer.dropuot", 0.1)
    assert info.value.code == "KB-001"
    codes = {r.code for r in rules_catalog()}
    assert {"KB-201", "KB-220", "KB-221", "KB-301"} <= codes
    text = format_catalog()
    assert "KB-001" in text and "KB-251" in text and "Warum:" in text


# ================================================================================================ A3 Ergebnis
def test_train_returns_a_structured_result():
    p = Project.from_preset("tabellen_klassifikation", **{**LEISE, "training.max_steps": 12})
    r = p.train()
    assert isinstance(r, list) and [x for x in r if "loss" in x]              # bisherige Nutzung bleibt
    assert r is p.last_result and r.stopped_by == "max_steps" and r.steps == 12 and r.ok
    assert r.params == sum(q.numel() for q in p.model.parameters()) and r.trainable_params == r.params
    assert r.macs_per_sample and r.macs_per_sample > 0 and r.seconds > 0
    assert r.best is not None and r.best_step is not None and r.curve["start"] is not None
    assert "Schritte" in r.summary() and r.as_dict()["stopped_by"] == "max_steps"


@pytest.mark.parametrize("over, reason", [
    ({"training.max_steps": None, "training.epochs": 1}, "epochs"),
    ({"training.max_steps": 400, "training.max_minutes": 1e-6}, "time_limit"),
    ({"training.max_steps": 400, "training.callbacks": [{"name": "early_stopping", "args": {"patience": 0,
                                                         "min_delta": 10.0}}], "training.eval_every_steps": 5},
     "early_stopping"),
])
def test_stop_reasons(over, reason):
    p = Project.from_preset("tabellen_klassifikation", **{**LEISE, **over})
    assert p.train().stopped_by == reason


def test_failed_training_still_leaves_a_result():
    p = Project.from_preset("tabellen_regression", **{**LEISE, "training.nan_policy": "raise",
                                                      "training.losses": [{"name": "formel", "expression": "log(-1 + 0 * error)"}]})
    with pytest.raises(TrainingError) as info:
        p.train()
    assert p.last_result.stopped_by == "nan" and not p.last_result.ok and info.value.result is p.last_result


# ================================================================================================ A5 Tensoren
def test_from_tensors_infers_task_preset_and_sizes():
    torch.manual_seed(0)
    x, y = torch.randn(120, 5), torch.randint(0, 3, (120,))
    p = Project.from_tensors(x, y, **LEISE)
    assert (p.config.model.name, p.config.model.args.input_dim, p.config.model.args.output_dim) == ("mlp", 5, 3)
    assert p.config.data.name == "tensors" and p.config.data.args.kind == "tabelle" and p.train().ok
    reg = Project.from_tensors(x, x.sum(1), **LEISE)
    assert reg.config.data.args.task == "regression" and reg.train().ok and reg.config.model.args.output_dim == 1
    tok = Project.from_tensors(torch.randint(0, 25, (48, 17)), **LEISE)
    assert tok.config.model.name == "transformer" and tok.train().ok and tok.config.model.args.vocab_size == 25
    img = Project.from_tensors(torch.randn(40, 1, 12, 12), torch.randint(0, 4, (40,)), **LEISE)
    assert img.config.model.name == "cnn" and img.train().ok


def test_from_tensors_accepts_numpy_arrays():
    pytest.importorskip("numpy")                   # NumPy ist optional – ohne NumPy gibt es keine NumPy-Arrays
    torch.manual_seed(0)
    x = torch.randn(120, 5)
    reg = Project.from_tensors(x.numpy(), x.sum(1).numpy(), **LEISE)
    assert reg.config.data.args.task == "regression" and reg.train().ok and reg.config.model.args.output_dim == 1


def test_train_data_argument_now_fits_sizes_and_saved_projects_ask_for_data(tmp_path):
    p = Project.from_preset("tabellen_klassifikation", **LEISE)
    p.train(train_data={"inputs": torch.randn(60, 9), "targets": torch.randint(0, 5, (60,))}, hold_out_test=False)
    assert (p.config.model.args.input_dim, p.config.model.args.output_dim) == (9, 5)
    import gc

    q = Project.from_tensors(torch.randn(50, 4), torch.randint(0, 2, (50,)), **LEISE)
    q.train()
    target = q.save(tmp_path / "speicher")
    del q
    gc.collect()                                   # wie ein neuer Prozess: die Tensoren gibt es nicht mehr
    loaded = Project.load(target)
    with pytest.raises(ConfigError, match="erneut übergeben"):
        loaded.data()
    loaded.use_data(torch.randn(50, 4), torch.randint(0, 2, (50,)))
    assert loaded.train().ok


# ================================================================================================ B1 Gewichtsvererbung
def _mlp(hidden, **extra):
    return Project.from_preset("tabellen_klassifikation", **{**LEISE, "training.max_steps": 30, "model.hidden_dims": hidden,
                                                             "model.layer.dropout": 0.0, **extra})


def test_morph_keeps_function_when_widening():
    plain = {"model.layer.norm": "identity", "model.layer.residual": "none"}
    parent = _mlp([32, 16], **plain)
    parent.train()
    x = parent.data().train["inputs"][:16]
    with torch.no_grad():
        ref = parent.model.eval()(x)
    child = _mlp([64, 32], **plain)
    report = child.morph_from(parent)
    with torch.no_grad():
        assert torch.allclose(child.model.eval()(x), ref, atol=1e-6)        # breiter, aber gleiche Funktion
    assert report.resized and report.inherited_fraction == 1.0
    deeper = _mlp([32, 16, 16], **plain)
    rep = deeper.morph_from(parent)
    assert rep.duplicated and "Gewichtsvererbung" in str(rep)


def test_evolution_children_inherit_parent_weights():
    p = _mlp([32, 32])
    space = {"model.hidden_dims": [[16, 16], [32, 32], [32, 32, 16]], "training.optimizer.lr": {"min": 1e-3, "max": 1e-2}}
    res = p.tune("evolution", space=space, population=3, generations=2, steps_per_trial=8, apply_best=False)
    children = [t for t in res.trials if t.generation == 1]
    assert children and all(t.inherited for t in children) and all(t.state is None for t in res.trials)
    off = p.tune("evolution", space=space, population=3, generations=2, steps_per_trial=8, apply_best=False,
                 inherit_weights=False)
    assert not any(t.inherited for t in off.trials)


# ================================================================================================ C1/C2/C4 Formeln
def test_formula_optimizer_reproduces_adam_and_sgd():
    torch.manual_seed(0)
    a, b = nn.Parameter(torch.randn(6)), None
    b = nn.Parameter(a.detach().clone())
    mine = registry("optimizer").build({"name": "formel", "args": {"lr": 0.01}}, [a])
    ref = torch.optim.Adam([b], lr=0.01)
    for _ in range(4):
        for w, o in ((a, mine), (b, ref)):
            o.zero_grad()
            (w ** 2).sum().backward()
            o.step()
    assert torch.allclose(a, b, atol=1e-6)
    sgd = registry("optimizer").build({"name": "formel", "args": {"lr": 0.1, "rule": "-lr * g"}}, [a])
    a.grad = torch.ones(6)
    before = a.detach().clone()
    sgd.step()
    assert torch.allclose(a, before - 0.1) and "m" not in sgd.state[a]         # ohne Momente kein Speicher dafür
    with pytest.raises(ConfigError):
        registry("optimizer").build({"name": "formel", "args": {"rule": "-lr * gradient"}}, [a])


def test_formula_attention_and_normalization():
    norm = registry("normalization").build({"name": "formel"}, 8)
    x = torch.randn(3, 8)
    assert torch.allclose(norm(x), nn.functional.layer_norm(x, (8,)), atol=1e-5)
    dyt = registry("normalization").build({"name": "formel", "expression": "g * tanh(c * x) + b", "learnable": "c=0.5"}, 8)
    assert torch.allclose(dyt(x), torch.tanh(0.5 * x), atol=1e-6) and {"g", "b", "consts.c"} <= {n for n, _ in dyt.named_parameters()}
    from ki_baukasten.components.attention import AttentionConfig, MultiHeadAttention

    torch.manual_seed(0)
    ref = MultiHeadAttention(16, AttentionConfig(num_heads=2, dropout=0.0)).eval()
    mine = MultiHeadAttention(16, AttentionConfig(num_heads=2, dropout=0.0, kernel={"name": "formel"})).eval()
    mine.load_state_dict(ref.state_dict(), strict=False)
    h = torch.randn(2, 5, 16)
    assert torch.allclose(mine(h, causal=True), ref(h, causal=True), atol=1e-5)    # score = s ≙ Softmax-Attention
    lm = Project.from_preset("sprachmodell_mini", **LEISE)
    heads = lm.config.get("model.block.mixer.num_heads")
    lm.update({"model.block.mixer.kernel": {"name": "formel", "score": "s - a * abs(pos)", "learnable": "a=0.1",
                                            "per_head": heads}})
    assert lm.train().ok


def test_per_neuron_auto_and_new_formula_functions():
    p = Project.from_preset("tabellen_klassifikation", **{**LEISE, "model.layer.activation": {
        "name": "formel", "expression": "x * sigmoid(a * x)", "learnable": "a=1.0", "per_neuron": "auto"}})
    assert p.train().ok
    widths = [tuple(m.consts["a"].shape) for m in p.model.modules() if type(m).__name__ == "FormulaActivation"]
    assert widths == [(128,), (128,), (64,)]                                   # je Schicht die eigene Breite
    x = torch.tensor([-2.0, -0.5, 0.5, 2.0], requires_grad=True)
    y = compile_formula("heaviside(x)", ["x"])(x=x)
    y.sum().backward()
    assert torch.equal(y.detach(), torch.tensor([0.0, 0.0, 1.0, 1.0])) and torch.equal(x.grad, torch.ones(4))
    pw = compile_formula("pwl(x, -1, 1)", ["x"])(x=torch.tensor([-3.0, 0.0, 3.0]))
    assert torch.equal(pw, torch.tensor([-3.0, -1.0, 1.0]))
    for fn in ("softsign", "tanhshrink", "sinc", "gauss", "square", "cube"):
        assert math.isfinite(float(compile_formula(f"{fn}(x)", ["x"])(x=torch.tensor(0.7))))
