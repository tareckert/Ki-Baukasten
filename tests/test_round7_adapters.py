"""LoRA-Varianten (rsLoRA, LoRA+, VeRA) und die Adapter-Verwaltung."""

import copy
import math

import pytest
import torch
from torch import nn

from ki_baukasten import Project
from ki_baukasten.memory.adapters import AdapterError, AdapterManager
from ki_baukasten.memory.lora import LoRAConfig, apply_lora, lora_parameter_count, merge_lora


def _net(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(12, 24), nn.ReLU(), nn.Linear(24, 24), nn.ReLU(), nn.Linear(24, 4))


def _cfg(**over):
    base = dict(enabled=True, rank=4, alpha=8.0, targets=".*", exclude=None, train_also=None)
    base.update(over)
    return LoRAConfig.from_dict(base)


X = torch.randn(32, 12)


def _randomize(model, scale=0.2, seed=1):
    g = torch.Generator().manual_seed(seed)
    for _, p in model.named_parameters():
        if p.requires_grad:
            with torch.no_grad():
                p.copy_(torch.randn(p.shape, generator=g) * scale)


# ================================================================================================ Varianten
def test_rslora_scales_by_inverse_square_root_of_rank():
    plain, rs = _net(), _net()
    apply_lora(plain, _cfg(rank=16, alpha=16.0))
    apply_lora(rs, _cfg(rank=16, alpha=16.0, rslora=True))
    assert plain[0].lora_scaling == pytest.approx(1.0) and rs[0].lora_scaling == pytest.approx(4.0)


def test_vera_trains_only_two_vectors_and_starts_at_the_base_model():
    base = _net()
    ref = base(X).detach()
    model = copy.deepcopy(base)
    names = apply_lora(model, _cfg(vera=True, rank=16))
    assert len(names) == 3
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {f"{i}.lora_vera_{k}" for i in (0, 2, 4) for k in "db"}
    assert torch.allclose(model(X), ref, atol=1e-6)                       # b = 0 → Start = Basismodell
    lora_model = copy.deepcopy(base)
    apply_lora(lora_model, _cfg(rank=16))
    vera_count, lora_count = lora_parameter_count(model)[0], lora_parameter_count(lora_model)[0]
    assert vera_count == 3 * 16 + (24 + 24 + 4) and vera_count * 4 < lora_count


def test_vera_learns_and_merges_exactly():
    torch.manual_seed(3)
    model = _net()
    apply_lora(model, _cfg(vera=True, rank=24, alpha=24.0))
    target = torch.randn(32, 4)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.05)
    losses = []
    for _ in range(60):
        loss = nn.functional.mse_loss(model(X), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] * 0.8
    before = model(X).detach()
    assert merge_lora(model) == 3
    assert not any(".lora_" in n for n, _ in model.named_parameters()) and not any("lora_A" in k for k in model.state_dict())
    assert torch.allclose(model(X), before, atol=1e-4)                    # eingerechnet = gleiche Ausgabe


def test_vera_matrices_are_rebuilt_from_the_seed_not_stored():
    a = _net()
    apply_lora(a, _cfg(vera=True, rank=8, vera_seed=5))
    _randomize(a)
    state = {k: v.clone() for k, v in a.state_dict().items()}
    assert not any(k.endswith(("lora_A", "lora_B")) for k in state)        # nur d und b werden gespeichert
    b = _net()
    apply_lora(b, _cfg(vera=True, rank=8, vera_seed=5))
    b.load_state_dict(state)
    assert torch.allclose(a(X), b(X), atol=1e-6)                                       # gleicher Seed → gleiche A/B
    c = _net()
    apply_lora(c, _cfg(vera=True, rank=8, vera_seed=6))
    c.load_state_dict(state)
    assert not torch.allclose(a(X), c(X), atol=1e-3)                                   # anderer Seed → anderes Ergebnis


def test_vera_rejects_dora():
    with pytest.raises(ValueError, match="VeRA"):
        apply_lora(_net(), _cfg(vera=True, use_dora=True))


def test_lora_plus_gives_matrix_b_a_larger_learning_rate():
    p = Project.from_preset("tabellen_klassifikation", **{
        "training.callbacks": [], "training.verbose": False, "training.max_steps": 3, "deployment.show_after_training": False,
        "memory.lora.enabled": True, "memory.lora.targets": ".*", "memory.lora.exclude": None, "memory.lora.plus_ratio": 16.0,
        "training.optimizer.lr": 0.001})
    p.train()
    groups = p.trainer.optimizers["main"].param_groups
    lrs = {}
    for g in groups:
        for n in g["names"]:
            lrs[n] = g["initial_lr"] if "initial_lr" in g else g["lr"]
    b_lrs = [v for n, v in lrs.items() if n.endswith("lora_B")]
    a_lrs = [v for n, v in lrs.items() if n.endswith("lora_A")]
    assert b_lrs and a_lrs
    assert all(v == pytest.approx(0.016) for v in b_lrs) and all(v == pytest.approx(0.001) for v in a_lrs)


# ================================================================================================ Adapter-Verwaltung
def _manager():
    model = _net()
    am = AdapterManager(model, _cfg(rank=4))
    return model, am


def test_adapters_switch_exactly_and_the_base_stays_untouched():
    model, am = _manager()
    base_out = model(X).detach()
    base_weights = [p.detach().clone() for p in model.parameters() if not p.requires_grad]
    am.add("a")
    _randomize(model, seed=11)
    out_a = model(X).detach()
    am.add("b", rank=6)                                       # anderer Rang
    _randomize(model, seed=22)
    out_b = model(X).detach()
    assert not torch.allclose(out_a, out_b, atol=1e-3) and not torch.allclose(out_a, base_out, atol=1e-3)
    am.activate("a")
    assert torch.allclose(model(X), out_a, atol=1e-6) and model[0].lora_A.shape[0] == 4
    am.activate("b")
    assert torch.allclose(model(X), out_b, atol=1e-6) and model[0].lora_A.shape[0] == 6
    with am.disabled():
        assert torch.allclose(model(X), base_out, atol=1e-6)
    assert all(torch.equal(w, p) for w, p in zip(base_weights, [q for q in model.parameters() if not q.requires_grad]))
    assert am.names() == ["a", "b"] and am.active == "b" and am.delta_norm("a") > 0


def test_add_without_activation_keeps_the_previous_adapter():
    model, am = _manager()
    am.add("a")
    _randomize(model)
    out = model(X).detach()
    am.add("b", activate=False)
    assert am.active == "a" and torch.allclose(model(X), out, atol=1e-6)


def test_adapter_save_and_load_roundtrip(tmp_path):
    model, am = _manager()
    am.add("a")
    _randomize(model, seed=5)
    out = model(X).detach()
    am.save("a", tmp_path / "a.pt")
    other = _net()
    am2 = AdapterManager(other, _cfg(rank=4))
    am2.load("geladen", tmp_path / "a.pt")
    assert torch.allclose(other(X), out, atol=1e-6) and am2.active == "geladen"
    with pytest.raises(AdapterError, match="gibt es schon"):
        am2.load("geladen", tmp_path / "a.pt")
    bad = tmp_path / "bad.pt"
    torch.save({"irgendwas": 1}, bad)
    with pytest.raises(AdapterError, match="keine Adapter-Datei"):
        am2.load("x", bad)


def test_combine_is_the_weighted_sum_of_the_deltas():
    model, am = _manager()
    base = _net()
    am.add("a")
    _randomize(model, seed=1)
    am.add("b")
    _randomize(model, seed=2)
    am.combine(["a", "b"], [0.7, 0.3], "mix", rank=8)         # Rang 4 + 4 reicht exakt
    am.activate("a"), am.activate("b")

    def delta(name):
        am.activate(name)
        return [m.lora_scaling * (m.lora_B @ m.lora_A) for m in model if isinstance(m, nn.Module) and getattr(m, "_ki_lora", False)]

    da, db, dm = delta("a"), delta("b"), delta("mix")
    for x, y, z in zip(da, db, dm):
        assert torch.allclose(0.7 * x + 0.3 * y, z, atol=1e-4)
    assert base is not model


def test_combine_and_other_errors_are_clear():
    model, am = _manager()
    am.add("a")
    with pytest.raises(AdapterError, match="unbekannt"):
        am.activate("nix")
    with pytest.raises(AdapterError, match="aktive Adapter"):
        am.remove("a")
    with pytest.raises(AdapterError, match="gibt es schon"):
        am.add("a")
    with pytest.raises(AdapterError, match="ein Gewicht"):
        am.combine(["a"], [0.5, 0.5], "x")
    pissa = AdapterManager(_net(), _cfg(init="pissa"))
    pissa.add("p1")
    with pytest.raises(AdapterError, match="PiSSA"):
        pissa.add("p2")
    vera_model = _net()
    vm = AdapterManager(vera_model, _cfg(vera=True, rank=8))
    vm.add("v1")
    vm.add("v2")
    with pytest.raises(AdapterError, match="nicht mischen"):
        vm.combine(["v1", "v2"], None, "mix")


def test_vera_adapters_switch_too_and_merge_removes_all_adapters():
    model = _net()
    am = AdapterManager(model, _cfg(vera=True, rank=8))
    am.add("v1")
    _randomize(model, seed=3)
    out1 = model(X).detach()
    am.add("v2")
    _randomize(model, seed=4)
    assert not torch.allclose(model(X), out1, atol=1e-3)
    am.activate("v1")
    assert torch.allclose(model(X), out1, atol=1e-6)
    assert am.merge("v1") == 3 and am.names() == [] and torch.allclose(model(X), out1, atol=1e-4)
    assert math.isfinite(float(model(X).sum()))
