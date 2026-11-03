"""Runde 8 – Steuerung bis auf einzelne Neuronen und Gewichte.

* Tensor-Chirurgie: ``lr_scale``/``weight_decay`` mit ``index`` wirken exakt nur auf den Ausschnitt (vorher galten sie
  stillschweigend für den ganzen Tensor), ``unfreeze`` mit ``index`` taut nur den Ausschnitt auf, ``tie`` mit ``index``
  wird klar abgelehnt.
* float32-Hauptgewichte (reines 16-Bit-Training): Nachbearbeitungen nach dem Schritt wirken auf die Hauptgewichte,
  ein Rücksprung bei Verlust-Spitzen verwirft sie.
* Modul-Chirurgie je Neuron: scale/add/noise/dropout/clamp/stop_gradient mit ``neurons``, dazu ``ablate`` und
  ``neuron_activation``.
"""

import copy

import pytest
import torch
from torch import nn

from ki_baukasten import ConfigError, Project, TensorRuleConfig, TensorSurgeon
from ki_baukasten.tensor import ModuleRuleConfig, ModuleSurgeon


def _net(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 3))


def _step(model, surgeon, opt, x, y):
    """Ein Trainingsschritt in der Reihenfolge des Trainers: backward → pre_step → step → post_step."""
    opt.zero_grad()
    nn.functional.mse_loss(model(x), y).backward()
    surgeon.pre_step(opt)
    opt.step()
    surgeon.post_step()


X, Y = torch.randn(16, 6), torch.randn(16, 3)


# ================================================================================================ Tensor-Ebene
@pytest.mark.parametrize("opt_name", ["sgd", "adam"])
def test_lr_scale_with_index_scales_only_the_slice_exactly(opt_name):
    make = (lambda ps: torch.optim.SGD(ps, lr=0.1, momentum=0.9)) if opt_name == "sgd" else (
        lambda ps: torch.optim.Adam(ps, lr=0.01))
    plain, ruled = _net(), _net()
    s_plain = TensorSurgeon(plain, []).apply_build()
    s_ruled = TensorSurgeon(ruled, [TensorRuleConfig(target=r"^0\.weight$", index="0:2, :",
                                                     op={"name": "lr_scale", "factor": 0.25})]).apply_build()
    s_plain.install_hooks()
    s_ruled.install_hooks()
    before = ruled[0].weight.detach().clone()
    _step(plain, s_plain, make(plain.parameters()), X, Y)
    _step(ruled, s_ruled, make(ruled.parameters()), X, Y)
    full = plain[0].weight.detach() - before
    part = ruled[0].weight.detach() - before
    assert torch.allclose(part[:2], 0.25 * full[:2], atol=1e-7)          # Ausschnitt: genau ein Viertel der Änderung
    assert torch.allclose(part[2:], full[2:], atol=1e-7)                  # Rest: unverändert gegenüber normal
    assert full[:2].abs().sum() > 0


def test_lr_scale_zero_on_single_neuron_keeps_it_fixed_over_training():
    model = _net()
    s = TensorSurgeon(model, [TensorRuleConfig(target=r"^2\.weight$", index="1, :", op={"name": "lr_scale", "factor": 0.0})])
    s.apply_build().install_hooks()
    opt = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.1)
    row = model[2].weight[1].detach().clone()
    for _ in range(5):
        _step(model, s, opt, X, Y)
    assert torch.equal(model[2].weight[1], row)                           # auch die Gewichtsabnahme der Gruppe
    assert not torch.equal(model[2].weight[0], row)


def test_weight_decay_with_index_adds_decoupled_decay_to_the_slice_only():
    plain, ruled = _net(), _net()
    s_plain = TensorSurgeon(plain, []).apply_build()
    s_ruled = TensorSurgeon(ruled, [TensorRuleConfig(target=r"^0\.weight$", index=":, 0",
                                                     op={"name": "weight_decay", "value": 0.5})]).apply_build()
    before = ruled[0].weight.detach().clone()
    _step(plain, s_plain, torch.optim.SGD(plain.parameters(), lr=0.1), X, Y)
    _step(ruled, s_ruled, torch.optim.SGD(ruled.parameters(), lr=0.1), X, Y)
    expect = plain[0].weight.detach().clone()
    expect[:, 0] -= 0.1 * 0.5 * before[:, 0]
    assert torch.allclose(ruled[0].weight, expect, atol=1e-7)


def test_unfreeze_with_index_trains_only_the_slice():
    model = _net()
    s = TensorSurgeon(model, [TensorRuleConfig(target=r"^0\.weight$", op="freeze"),
                              TensorRuleConfig(target=r"^0\.weight$", index="2:4, :", op="unfreeze")])
    s.apply_build().install_hooks()
    assert model[0].weight.requires_grad
    before = model[0].weight.detach().clone()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(3):
        _step(model, s, opt, X, Y)
    changed = (model[0].weight.detach() != before).any(dim=1)
    assert changed.tolist() == [False, False, True, True, False, False, False, False]


def test_tie_with_index_is_rejected_clearly():
    model = _net()
    rule = TensorRuleConfig(target=r"^0\.bias$", index="0:2", op={"name": "tie", "source": "0.bias"})
    with pytest.raises(ConfigError, match="tie"):
        TensorSurgeon(model, [rule]).apply_build()


# ================================================================================================ Hauptgewichte
def _bf16_project(**over):
    base = {"training.callbacks": [], "training.verbose": False, "deployment.show_after_training": False,
            "training.logging.backends": [], "training.max_steps": 6, "memory.param_dtype": "bfloat16",
            "memory.master_weights": "an"}
    base.update(over)
    return Project.from_preset("tabellen_klassifikation", **base)


def test_post_step_rules_act_on_fp32_master_weights():
    p = _bf16_project(tensor_rules=[{"module_type": "Linear", "param_kind": "weight",
                                           "op": {"name": "constraint", "kind": "max_norm", "value": 0.05}}])
    p.train()
    tr = p.trainer
    assert tr._masters, "Hauptgewichte sollten aktiv sein"
    params = dict(p.model.named_parameters())
    for name, q in params.items():
        if name.endswith("weight") and q.dim() == 2 and id(q) in tr._masters:
            master = tr._masters[id(q)]
            assert float(master.norm(dim=1).max()) <= 0.05 + 1e-5, name        # vorher: nur die 16-Bit-Kopie begrenzt


def test_rollback_with_master_weights_really_goes_back():
    """Rücksprung bei Verlust-Spitzen: vorher überschrieb das veraltete float32-Hauptgewicht den Rücksprung sofort."""
    p = _bf16_project(**{"training.max_steps": 3, "training.stability.spike_guard": True,
                         "training.stability.spike_action": "rollback"})
    p.train()
    tr = p.trainer
    tr._save_good_state()
    good = {n: t.clone() for n, t in tr._good_state[0].items()}
    q = next(q for q in p.model.parameters() if id(q) in tr._masters)
    tr._masters[id(q)].add_(1.0)                                                 # Training ist „weitergelaufen“
    q.data.copy_(tr._masters[id(q)])
    tr._loss_ema = 1.0
    tr._handle_spike(p.trainer.paradigm.primary_key, 1e9)
    assert not tr._masters                                                       # alte Hauptgewichte verworfen
    name = next(n for n, x in p.model.named_parameters() if x is q)
    q.grad = torch.zeros_like(q)
    swapped = tr._master_enter([q])
    try:
        assert torch.equal(q.data, good[name].float())                           # neu aus dem guten Stand abgeleitet
    finally:
        tr._master_exit(swapped)
        q.grad = None


# ================================================================================================ Modul-Ebene (Neuronen)
def _apply(model, *rules):
    return ModuleSurgeon(model, [ModuleRuleConfig(**r) for r in rules]).apply()


def test_ablate_selected_neurons_only():
    model = _net()
    ref = model(X).detach()
    hidden_ref = model[0](X).detach()
    _apply(model, {"target": "0", "match": "exact", "op": {"name": "ablate", "neurons": "1,3"}})
    hidden = model[0](X)
    assert torch.equal(hidden[:, [1, 3]], torch.zeros(16, 2))
    keep = [0, 2, 4, 5, 6, 7]
    assert torch.equal(hidden[:, keep], hidden_ref[:, keep])
    assert not torch.allclose(model(X), ref)


def test_mean_ablation_replaces_with_batch_mean_per_neuron():
    model = _net()
    raw = model[0](X).detach()
    _apply(model, {"target": "0", "match": "exact", "op": {"name": "ablate", "neurons": "0:2", "mode": "mittelwert"}})
    out = model[0](X)
    assert torch.allclose(out[:, :2], raw[:, :2].mean(dim=0, keepdim=True).expand(16, 2))


def test_mean_ablation_on_conv_channels_uses_channel_axis():
    conv = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1))
    x = torch.randn(3, 2, 5, 5)
    raw = conv[0](x).detach()
    _apply(conv, {"target": "0", "match": "exact", "op": {"name": "ablate", "neurons": "2", "dim": 1, "mode": "mittelwert"}})
    out = conv[0](x)
    assert torch.allclose(out[:, 2], raw[:, 2].mean().expand(3, 5, 5), atol=1e-6)
    assert torch.equal(out[:, :2], raw[:, :2])


def test_stop_gradient_for_single_neurons_blocks_only_their_weights():
    model = _net()
    _apply(model, {"target": "0", "match": "exact", "op": {"name": "stop_gradient", "neurons": "0:4"}})
    nn.functional.mse_loss(model(X), Y).backward()
    g = model[0].weight.grad
    assert torch.equal(g[:4], torch.zeros_like(g[:4])) and g[4:].abs().sum() > 0


def test_neuron_activation_replaces_the_activation_for_chosen_neurons():
    model = _net()
    pre = model[0](X).detach()
    _apply(model, {"module_type": "GELU", "op": {"name": "neuron_activation", "activation": "tanh", "neurons": "0:3"}})
    out = model[1](pre)
    assert torch.allclose(out[:, :3], torch.tanh(pre[:, :3]))
    assert torch.allclose(out[:, 3:], nn.functional.gelu(pre[:, 3:]))


def test_scale_add_clamp_dropout_on_neurons():
    model = _net()
    raw = model[0](X).detach()
    _apply(model,
           {"target": "0", "match": "exact", "op": {"name": "scale_output", "factor": 2.0, "neurons": "0"}},
           {"target": "0", "match": "exact", "op": {"name": "add_output", "value": 1.0, "neurons": "1"}},
           {"target": "0", "match": "exact", "op": {"name": "clamp_output", "max": 0.0, "neurons": "2"}})
    out = model[0](X)
    assert torch.allclose(out[:, 0], 2 * raw[:, 0]) and torch.allclose(out[:, 1], raw[:, 1] + 1)
    assert (out[:, 2] <= 0).all() and torch.equal(out[:, 3:], raw[:, 3:])
    drop = _net()
    _apply(drop, {"target": "0", "match": "exact", "op": {"name": "output_dropout", "p": 1.0, "neurons": "5:"}})
    hidden = drop[0](X)
    assert torch.equal(hidden[:, 5:], torch.zeros(16, 3))
    drop.eval()
    assert drop[0](X)[:, 5:].abs().sum() > 0                                     # Dropout nur im Training


def test_neuron_selection_errors_are_clear():
    with pytest.raises(ConfigError, match="nicht lesbar"):
        ModuleRuleConfig(target="0", op={"name": "ablate", "neurons": "a:b"})
    model = _net()
    _apply(model, {"target": "0", "match": "exact", "op": {"name": "ablate", "neurons": "12"}})
    with pytest.raises(ConfigError, match="Neuron 12 gibt es nicht"):
        model(X)
    with pytest.raises(ConfigError, match="min' oder 'max"):
        _apply(_net(), {"target": "0", "match": "exact", "op": {"name": "clamp_output"}})


def test_neuron_rules_through_the_project_api():
    p = Project.from_preset("tabellen_klassifikation", **{
        "training.callbacks": [], "training.verbose": False, "deployment.show_after_training": False,
        "training.logging.backends": [], "training.max_steps": 4,
        "module_rules": [{"module_type": "Linear", "scope": "nur_einer", "pick": "0",
                          "op": {"name": "ablate", "neurons": "0:4"}}],
        "tensor_rules": [{"module_type": "Linear", "param_kind": "weight", "scope": "nur_einer", "pick": "-1",
                          "index": "0, :", "op": {"name": "lr_scale", "factor": 0.0}}]})
    model = copy.deepcopy(p._ensure_model())
    p.train()
    last = [m for m in p.model.modules() if isinstance(m, nn.Linear)][-1]
    first_before = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    assert torch.equal(last.weight[0], first_before.weight[0])                   # Neuron 0 des Kopfes lernt nicht
    assert not torch.equal(last.weight[1], first_before.weight[1])
