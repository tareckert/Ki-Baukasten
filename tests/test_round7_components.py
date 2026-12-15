"""Runde 7 / C: neue Optimierer, Verluste, Metriken, Mixer, Präferenz-Verfahren, Merging, Upcycling."""

import math

import pytest
import torch
from torch import nn

import ki_baukasten as kb
from ki_baukasten import MemoryConfig, Trainer, TrainingConfig
from ki_baukasten.components.cache import KVCacheConfig, ModelCache
from ki_baukasten.components.mixers import MIXERS
from ki_baukasten.core import ConfigError
from ki_baukasten.models import build_model
from ki_baukasten.tensor.merge import (
    check_compatible, merge_dare, merge_slerp, merge_states, merge_ties, task_vectors,
)
from ki_baukasten.tensor.upcycle import upcycle_to_moe
from ki_baukasten.training.losses import LOSSES
from ki_baukasten.training.metrics import METRICS, direction
from ki_baukasten.training.metrics_extra import bootstrap_ci
from ki_baukasten.training.optimizers import OPTIMIZERS
from ki_baukasten.training.optim_extra import GaLoreAdamW, Prodigy, ScheduleFreeAdamW
from ki_baukasten.ui.cli import main as cli


def build(registry, name, **kw):
    comp = registry.get(name)
    return comp.factory(comp.config_cls(**kw))


# ------------------------------------------------------------------------------------------ Optimierer
def _regression(name, steps=150, **kw):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 1))
    x = torch.randn(128, 16)
    y = x[:, :4].sum(1, keepdim=True).tanh()
    comp = OPTIMIZERS.get(name)
    cfg = comp.config_cls(**kw)
    opt = comp.factory(cfg, [{"params": list(model.parameters()), "lr": cfg.lr}])
    first = last = None
    for _ in range(steps):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        first = first if first is not None else float(loss)
        loss.backward()
        opt.step()
    if hasattr(opt, "eval"):
        opt.eval()
    last = float(((model(x) - y) ** 2).mean())
    return first, last, opt


@pytest.mark.parametrize("name,kw", [
    ("prodigy", {"lr": 1.0}), ("schedulefree", {"lr": 1e-2, "warmup_steps": 10}), ("lamb", {"lr": 1e-2}),
    ("lars", {"lr": 1.0, "trust_coef": 0.02}), ("adan", {"lr": 5e-3}), ("adabelief", {"lr": 1e-2}),
    ("ademamix", {"lr": 1e-2, "betas": [0.9, 0.999, 0.99], "alpha": 2.0}), ("signum", {"lr": 1e-3}),
    ("galore", {"lr": 1e-2, "rank": 8, "min_dim": 8}),
])
def test_new_optimizers_converge(name, kw):
    first, last, _ = _regression(name, **kw)
    assert last < first * 0.2, (name, first, last)


def test_prodigy_estimates_its_own_step_size():
    _, _, opt = _regression("prodigy", lr=1.0)
    assert isinstance(opt, Prodigy) and opt.d > 1e-4                      # von d0 = 1e-6 aus gewachsen


def test_ademamix_without_long_memory_is_adam():
    """alpha = 0 → AdEMAMix reduziert sich auf Adam (bis auf Gewichtsverfall) – Referenzprüfung gegen torch.optim."""
    torch.manual_seed(1)
    w1 = nn.Parameter(torch.randn(6, 4))
    w2 = nn.Parameter(w1.detach().clone())
    a = OPTIMIZERS.get("ademamix").factory(OPTIMIZERS.get("ademamix").config_cls(lr=1e-2, alpha=0.0, weight_decay=0.0),
                                           [{"params": [w1], "lr": 1e-2}])
    b = torch.optim.Adam([w2], lr=1e-2)
    for _ in range(10):
        g = torch.randn(6, 4)
        w1.grad, w2.grad = g.clone(), g.clone()
        a.step()
        b.step()
    assert torch.allclose(w1, w2, atol=1e-6)


def test_galore_small_matrices_follow_plain_adamw_and_big_ones_save_state():
    torch.manual_seed(2)
    w1, w2 = nn.Parameter(torch.randn(8, 8)), None
    w2 = nn.Parameter(w1.detach().clone())
    a = GaLoreAdamW([w1], lr=1e-2, rank=16, weight_decay=0.0)            # Rang ≥ Seitenlänge → normales Adam
    b = torch.optim.AdamW([w2], lr=1e-2, weight_decay=0.0)
    for _ in range(5):
        g = torch.randn(8, 8)
        w1.grad, w2.grad = g.clone(), g.clone()
        a.step()
        b.step()
    assert torch.allclose(w1, w2, atol=1e-6)
    big = nn.Parameter(torch.randn(512, 512))
    big.grad = torch.randn(512, 512)
    g = GaLoreAdamW([big], rank=32, min_dim=64)
    g.step()
    adam = torch.optim.AdamW([nn.Parameter(torch.randn(512, 512))])
    p = adam.param_groups[0]["params"][0]
    p.grad = torch.randn_like(p)
    adam.step()
    adam_bytes = sum(v.numel() * 4 for v in adam.state[p].values() if isinstance(v, torch.Tensor) and v.numel() > 1)
    assert g.projected_state_bytes() < adam_bytes / 5


def test_lamb_step_is_proportional_to_weight_norm():
    w = nn.Parameter(torch.randn(16, 16) * 3)
    w.grad = torch.randn(16, 16)
    before = w.detach().clone()
    OPTIMIZERS.get("lamb").factory(OPTIMIZERS.get("lamb").config_cls(lr=0.01), [{"params": [w], "lr": 0.01}]).step()
    ratio = float((w - before).norm() / before.norm())
    assert ratio == pytest.approx(0.01, rel=0.05)                         # Schritt ≈ lr · ‖w‖


def test_signum_moves_every_weight_by_exactly_lr():
    w = nn.Parameter(torch.zeros(10))
    w.grad = torch.randn(10)
    OPTIMIZERS.get("signum").factory(OPTIMIZERS.get("signum").config_cls(lr=0.1), [{"params": [w], "lr": 0.1}]).step()
    assert torch.allclose(w.abs(), torch.full((10,), 0.1))


def test_schedule_free_switches_between_training_and_average():
    torch.manual_seed(3)
    model = nn.Linear(4, 1)
    opt = ScheduleFreeAdamW(model.parameters(), lr=0.05, warmup_steps=0)
    x = torch.randn(32, 4)
    for _ in range(20):
        opt.zero_grad()
        model(x).pow(2).mean().backward()
        opt.step()
    y_weights = model.weight.detach().clone()
    opt.eval()
    x_weights = model.weight.detach().clone()
    assert not torch.allclose(x_weights, y_weights)                       # Mittelwert ≠ Trainingspunkt
    opt.train()
    assert torch.allclose(model.weight, y_weights, atol=1e-6)             # Hin- und Zurückschalten ist verlustfrei
    opt.eval()
    with pytest.raises(RuntimeError, match="eval"):
        opt.step()


def _lm_project(optimizer, scheduler="constant", epochs=2, **extra):
    p = kb.Project.from_preset("sprachmodell_mini")
    p.update({"training.epochs": epochs, "training.verbose": False, "training.optimizer": optimizer,
              "training.scheduler.name": scheduler, **extra})
    return p


@pytest.mark.slow
def test_schedule_free_trainer_integration():
    p = _lm_project({"name": "schedulefree", "args": {"lr": 3e-3, "warmup_steps": 5}},
                    **{"training.callbacks": [{"name": "early_stopping", "args": {"patience": 5}}]})
    p.train()
    opt = p.trainer.optimizers["main"]
    assert opt.param_groups[0]["train_mode"] is False                     # am Ende: Mittelwert eingesetzt
    final = [q.detach().clone() for q in p.model.parameters()]
    metrics = p.trainer.evaluate(p.data().train)
    assert opt.param_groups[0]["train_mode"] is False                     # evaluate() ändert den Zustand nicht
    assert all(torch.equal(a, b) for a, b in zip(final, p.model.parameters()))
    assert math.isfinite(metrics["val_loss"])


class _SaveAtEpochEnd:
    """Test-Callback: speichert am Ende von Epoche ``epoch`` den vollständigen Zustand."""

    def __init__(self, path, epoch):
        self.path, self.epoch = path, epoch

    def __getattr__(self, name):                 # alle anderen Hooks: nichts tun
        return lambda *a, **k: None

    def on_epoch_end(self, trainer, epoch, metrics):
        if epoch == self.epoch:
            trainer.save_checkpoint(self.path)


@pytest.mark.parametrize("optimizer", [{"name": "adamw", "args": {"lr": 3e-3}},
                                       {"name": "schedulefree", "args": {"lr": 3e-3, "warmup_steps": 5}},
                                       {"name": "prodigy", "args": {"lr": 1.0}}])
def test_resume_at_epoch_boundary_is_bit_identical(tmp_path, optimizer):
    """Ein am Epochenende gespeicherter Stand setzt mit der nächsten Epoche fort – und liefert exakt dasselbe Modell
    wie ein ununterbrochener Lauf (früher hätte das Fortsetzen diese Epoche übersprungen)."""
    data = {"inputs": (torch.arange(12).unsqueeze(0) + torch.randint(0, 16, (96, 1), generator=torch.Generator().manual_seed(0))) % 16}

    def trainer(epochs, callbacks=None, resume=None):
        torch.manual_seed(0)
        m = build_model({"name": "transformer", "args": {"vocab_size": 16, "d_model": 16, "n_layers": 1,
                                                          "block": {"mixer.num_heads": 2, "dropout": 0.1}}})
        cfg = TrainingConfig(paradigm="causal_lm", epochs=epochs, batch_size=16, optimizer=optimizer, verbose=False,
                             seed=7, scheduler={"name": "constant"}, resume_from=resume, validation_split=0.1)
        return Trainer(m, cfg, callbacks=callbacks)

    full = trainer(3)
    full.fit(data)
    ck = tmp_path / "epoche_2.pt"
    first = trainer(3, callbacks=[_SaveAtEpochEnd(ck, 1)])
    first.fit(data)
    resumed = trainer(3, resume=str(ck))
    resumed.fit(data)
    assert resumed.global_step == full.global_step == first.global_step
    for a, b in zip(full.model.parameters(), resumed.model.parameters()):
        assert torch.equal(a, b)


@pytest.mark.slow
def test_new_optimizers_work_through_project_api():
    for name, args in (("prodigy", {"lr": 1.0}), ("adan", {"lr": 2e-3}), ("galore", {"lr": 3e-3, "rank": 16, "min_dim": 32})):
        h = _lm_project({"name": name, "args": args}, scheduler="warmup_cosine", epochs=1).train()
        assert math.isfinite(h[-1]["val_loss"])


# ------------------------------------------------------------------------------------------ Verluste
def test_triplet_prefers_separated_embeddings():
    torch.manual_seed(0)
    y = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
    sep = torch.nn.functional.one_hot(y, 3).float() @ torch.randn(3, 4) * 5
    rnd = torch.randn(8, 4, requires_grad=True)
    for mining in ("batch_hard", "semi_hard", "all"):
        loss = build(LOSSES, "triplet", mining=mining)
        assert float(loss(sep, y)) == pytest.approx(0.0, abs=1e-6)
        value = loss(rnd, y)
        value.backward()
        assert float(value) > 0 and rnd.grad.abs().sum() > 0
    assert float(build(LOSSES, "triplet")(torch.randn(4, 3, requires_grad=True), torch.tensor([0, 1, 2, 3]))) == 0.0


def test_supcon_is_lower_for_clustered_classes():
    torch.manual_seed(0)
    y = torch.tensor([0, 0, 1, 1, 2, 2])
    clustered = torch.nn.functional.one_hot(y, 3).float() @ torch.randn(3, 8) + 0.01 * torch.randn(6, 8)
    loss = build(LOSSES, "supcon")
    assert float(loss(clustered, y)) < float(loss(torch.randn(6, 8), y)) / 2
    assert math.isfinite(float(loss(torch.randn(6, 2, 8), y)))               # zwei Ansichten


def test_ctc_matches_torch_reference():
    torch.manual_seed(0)
    logits = torch.randn(3, 10, 5, requires_grad=True)
    target = torch.tensor([[1, 2, 3], [4, 1, -100], [2, -100, -100]])
    ours = build(LOSSES, "ctc")(logits, target)
    ref = torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0, 1), torch.tensor([1, 2, 3, 4, 1, 2]),
                                       torch.full((3,), 10), torch.tensor([3, 2, 1]), zero_infinity=True)
    assert float(ours) == pytest.approx(float(ref), rel=1e-5)
    ours.backward()
    assert logits.grad.abs().sum() > 0


def test_tversky_reduces_to_dice_and_weights_false_negatives():
    torch.manual_seed(0)
    p, t = torch.randn(4, 1, 8, 8), (torch.rand(4, 1, 8, 8) > 0.5).float()
    tv = build(LOSSES, "tversky", alpha=0.5, beta=0.5, smooth=1.0)
    dice = build(LOSSES, "dice", smooth=1.0)
    assert float(tv(p, t)) == pytest.approx(float(dice(p, t)), abs=0.02)
    miss = torch.full((1, 1, 4, 4), -6.0)                                     # sagt „nichts“ vorher
    truth = torch.ones(1, 1, 4, 4)
    assert float(build(LOSSES, "tversky", alpha=0.1, beta=0.9)(miss, truth)) >= \
        float(build(LOSSES, "tversky", alpha=0.9, beta=0.1)(miss, truth)) - 1e-6
    assert math.isfinite(float(build(LOSSES, "tversky", gamma=0.75)(torch.randn(2, 3, 4, 4), torch.randint(0, 3, (2, 4, 4)))))


def test_poly1_equals_cross_entropy_at_zero_epsilon_and_logit_adjustment_shifts_logits():
    logits, target = torch.randn(6, 5), torch.randint(0, 5, (6,))
    assert float(build(LOSSES, "poly1", epsilon=0.0)(logits, target)) == pytest.approx(
        float(torch.nn.functional.cross_entropy(logits, target)), rel=1e-6)
    assert float(build(LOSSES, "poly1", epsilon=2.0)(logits, target)) > float(build(LOSSES, "poly1", epsilon=0.0)(logits, target))
    flat = build(LOSSES, "logit_adjusted", class_counts=[1, 1, 1])
    assert float(flat(logits[:, :3], target % 3)) == pytest.approx(
        float(torch.nn.functional.cross_entropy(logits[:, :3], target % 3)), rel=1e-6)
    skew = build(LOSSES, "logit_adjusted", class_counts=[1000, 10, 1])
    with pytest.raises(ValueError, match="class_counts"):
        skew(logits, target)


def test_ordinal_emd_orders_errors_by_distance():
    loss = build(LOSSES, "ordinal_emd")
    t = torch.tensor([2])
    scores = {name: float(loss(torch.nn.functional.one_hot(torch.tensor([i]), 5).float() * 8, t)) for name, i in
              (("richtig", 2), ("nah", 1), ("fern", 0))}
    assert scores["richtig"] < scores["nah"] < scores["fern"]


def test_asymmetric_and_laplace_losses_are_finite_with_gradients():
    logits = torch.randn(4, 10, requires_grad=True)
    t = (torch.rand(4, 10) > 0.8).float()
    value = build(LOSSES, "asymmetric")(logits, t)
    value.backward()
    assert math.isfinite(float(value)) and logits.grad.abs().sum() > 0
    pred = torch.randn(5, 2, requires_grad=True)
    v = build(LOSSES, "laplace_nll")(pred, torch.randn(5))
    v.backward()
    assert math.isfinite(float(v))


# ------------------------------------------------------------------------------------------ Metriken
def metric(name, **kw):
    return build(METRICS, name, **kw)


def test_new_metrics_known_values():
    y = torch.tensor([0, 0, 1, 1, 2, 2])
    perfect = torch.nn.functional.one_hot(y, 3).float()
    assert metric("cohen_kappa")(perfect, y) == pytest.approx(1.0)
    assert metric("auprc")(perfect * 5, y) == pytest.approx(1.0)
    assert metric("mrr")(perfect, y) == pytest.approx(1.0)
    # Kappa: Beispiel mit bekannter Konfusionsmatrix [[2,0],[1,1]] → p_o = 0.75, p_e = 0.5 → κ = 0.5
    yy, pp = torch.tensor([0, 0, 1, 1]), torch.tensor([[1., 0.], [1., 0.], [1., 0.], [0., 1.]])
    assert metric("cohen_kappa")(pp, yy) == pytest.approx(0.5)
    hyp = torch.tensor([[1, 2, 3, 4, 0], [5, 6, 7, 0, 0]])
    ref = torch.tensor([[1, 2, 9, 4, 0], [5, 6, 7, 8, 0]])
    assert metric("wer")(hyp, ref) == pytest.approx(0.25)                       # (1 + 1) / (4 + 4)
    assert metric("rouge_1")(hyp, hyp) == pytest.approx(1.0) and metric("rouge_l")(hyp, ref) < 1.0
    scores = torch.tensor([[0.9, 0.1, 0.8, 0.2]])
    assert metric("ndcg", k=4)(scores, torch.tensor([[1., 0., 1., 0.]])) == pytest.approx(1.0)
    assert metric("ndcg", k=4)(scores, torch.tensor([[0., 1., 0., 1.]])) < 0.7
    p = torch.randn(50)
    assert metric("spearman")(p, torch.exp(p)) == pytest.approx(1.0)                # monoton → Rang 1
    assert metric("pearson")(p, 3 * p + 1) == pytest.approx(1.0)
    assert metric("rmsle")(torch.tensor([1., 3.]), torch.tensor([1., 3.])) == 0.0


def test_metric_directions_and_bootstrap():
    assert direction("val_ndcg") == "max" and direction("test_wer") == "min" and direction("val_auprc") == "max"
    torch.manual_seed(0)
    y = torch.randint(0, 3, (300,))
    logits = torch.nn.functional.one_hot(y, 3).float() * 2 + torch.randn(300, 3)
    value, lo, hi = bootstrap_ci(metric("accuracy"), logits, y, n_boot=100)
    assert lo <= value <= hi and hi - lo < 0.2
    small = bootstrap_ci(metric("accuracy"), logits[:20], y[:20], n_boot=100)
    assert (small[2] - small[1]) > (hi - lo)                                        # weniger Daten → breiteres Intervall


# ------------------------------------------------------------------------------------------ Mixer
def _mixer(name, d=32, **kw):
    comp = MIXERS.get(name)
    return comp.factory(comp.config_cls(**kw), d).eval()


@pytest.mark.parametrize("name,kw", [("diff_attention", {"num_heads": 4}), ("diff_attention", {"num_heads": 4, "num_kv_heads": 2}),
                                      ("retention", {"num_heads": 4, "chunk_size": 5}), ("hyena", {})])
def test_new_mixers_are_causal(name, kw):
    torch.manual_seed(0)
    m = _mixer(name, **kw)
    x = torch.randn(2, 12, 32)
    y = m(x, causal=True)
    x2 = x.clone()
    x2[:, 8:] += 1.0
    assert y.shape == x.shape and torch.allclose(y[:, :8], m(x2, causal=True)[:, :8], atol=1e-5)


@pytest.mark.parametrize("name,kw", [("diff_attention", {"num_heads": 4}), ("diff_attention", {"num_heads": 4, "num_kv_heads": 2}),
                                      ("retention", {"num_heads": 4, "chunk_size": 3})])
def test_mixer_cache_equals_full_computation(name, kw):
    torch.manual_seed(0)
    m = _mixer(name, **kw)
    x = torch.randn(2, 12, 32)
    full = m(x, causal=True)
    cache = ModelCache(1, KVCacheConfig())
    parts = [m(x[:, :7], causal=True, cache=cache[0])] + [m(x[:, t:t + 1], causal=True, cache=cache[0]) for t in range(7, 12)]
    assert torch.allclose(torch.cat(parts, 1), full, atol=1e-4)


def test_retention_is_independent_of_chunk_size_and_has_constant_state():
    torch.manual_seed(0)
    x = torch.randn(1, 20, 32)
    outs = []
    for chunk in (1, 4, 20, 64):
        torch.manual_seed(1)
        outs.append(_mixer("retention", num_heads=4, chunk_size=chunk)(x, causal=True))
    for o in outs[1:]:
        assert torch.allclose(outs[0], o, atol=1e-5)
    m = _mixer("retention", num_heads=4)
    cache = ModelCache(1, KVCacheConfig())
    m(x[:, :5], causal=True, cache=cache[0])
    small = cache.nbytes()
    m(x[:, 5:20], causal=True, cache=cache[0])
    assert cache.nbytes() == small                                                  # Zustand wächst nicht mit der Länge


def test_diff_attention_lambda_and_masking():
    m = _mixer("diff_attention", num_heads=4)
    assert float(m._lambda()) == pytest.approx(0.8, abs=0.2)                        # λ_init ± kleine Anteile
    x = torch.randn(2, 6, 32)
    mask = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    out = m(x, key_padding_mask=mask, causal=False)
    assert torch.isfinite(out).all()
    with pytest.raises(ValueError, match="teilbar"):
        MIXERS.get("diff_attention").factory(MIXERS.get("diff_attention").config_cls(num_heads=5), 32)


@pytest.mark.parametrize("mixer", ["retention", "diff_attention", "hyena"])
def test_language_model_trains_and_generates_with_new_mixers(mixer):
    p = kb.Project.from_preset("sprachmodell_mini")
    p.update({"model.layer_overrides": {"0::2": {"mixer": mixer}}, "training.epochs": 1, "training.verbose": False})
    h = p.train()
    assert math.isfinite(h[-1]["val_loss"])
    assert p.generate("ab", max_new_tokens=4) is not None
    cache_ok = p.model.supports_cache()
    assert cache_ok == (mixer != "hyena")                                           # Hyena: ohne Cache (rechnet neu)


# ------------------------------------------------------------------------------------------ Präferenz-Verfahren
V = 8


def _prefs(n=128, T=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    ch, rj = torch.randint(0, V, (n, T), generator=g), torch.randint(0, V, (n, T), generator=g)
    ch[:, 2:] = torch.where(torch.rand(n, T - 2, generator=g) < 0.7, torch.full((n, T - 2), 3), ch[:, 2:])
    rj[:, 2:] = torch.where(torch.rand(n, T - 2, generator=g) < 0.7, torch.full((n, T - 2), 5), rj[:, 2:])
    return {"chosen": ch, "rejected": rj}


def _tcfg(**kw):
    kw.setdefault("epochs", 5)
    kw.setdefault("batch_size", 32)
    kw.setdefault("optimizer", {"name": "adamw", "args": {"lr": 3e-3}})
    return TrainingConfig(verbose=False, **kw)


def _lm():
    return build_model({"name": "transformer", "args": {"vocab_size": V, "d_model": 32, "n_layers": 2}})


@pytest.mark.parametrize("paradigm", ["dpo", "orpo", "simpo"])
def test_preference_methods_learn_which_answer_is_better(paradigm):
    torch.manual_seed(0)
    tr = Trainer(_lm(), _tcfg(paradigm=paradigm))
    tr.fit(_prefs(), _prefs(64, seed=1))
    assert [h for h in tr.history if "val_accuracy" in h][-1]["val_accuracy"] > 0.9


def test_kto_learns_from_unpaired_feedback():
    torch.manual_seed(0)
    d = _prefs()
    seq = torch.cat([d["chosen"], d["rejected"]])
    label = torch.cat([torch.ones(128), torch.zeros(128)])
    perm = torch.randperm(256)
    tr = Trainer(_lm(), _tcfg(paradigm="kto"))
    tr.fit({"sequence": seq[perm], "label": label[perm]})
    last = tr.history[-1]
    assert last["val_reward_good"] > last["val_reward_bad"]


def test_dpo_with_lora_needs_no_reference_copy_and_matches_copy_at_start():
    torch.manual_seed(0)
    data = _prefs(64)
    lora = MemoryConfig.from_dict({"lora": {"enabled": True, "rank": 4}})
    tr = Trainer(_lm(), _tcfg(paradigm="dpo", epochs=1), lora)
    assert tr.paradigm.reference is None and tr.paradigm.mode == "auto"
    batch = {k: v[:16] for k, v in data.items()}
    loss_adapter, _ = tr.paradigm.compute(tr, batch, train=False)
    tr.paradigm.reference = None
    # Mit Kopie: LoRA-B = 0 → Referenz == Richtlinie → gleicher Verlust (log 2)
    assert float(loss_adapter) == pytest.approx(math.log(2), abs=1e-4)
    with pytest.raises(ConfigError, match="LoRA"):
        Trainer(_lm(), _tcfg(paradigm={"name": "dpo", "args": {"reference": "adapter_off"}}))
    tr.fit(data, _prefs(32, seed=2))
    assert [h for h in tr.history if "val_accuracy" in h][-1]["val_accuracy"] > 0.8


def test_precomputed_reference_and_chunked_logprobs_are_equivalent():
    from ki_baukasten.training.paradigms import sequence_logprob, token_logprobs

    torch.manual_seed(0)
    logits = torch.randn(3, 20, 11, requires_grad=True)
    target = torch.randint(0, 11, (3, 20))
    full = token_logprobs(logits, target)
    chunked = token_logprobs(logits, target, chunk=6)
    assert torch.allclose(full, chunked, atol=1e-6)
    g1, = torch.autograd.grad(full.sum(), logits, retain_graph=True)
    g2, = torch.autograd.grad(chunked.sum(), logits)
    assert torch.allclose(g1, g2, atol=1e-6)
    model = _lm()
    seq = torch.randint(0, V, (4, 9))
    a, n = sequence_logprob(model, seq, None, 0)
    b, _ = sequence_logprob(model, seq, None, 3)
    assert torch.allclose(a, b, atol=1e-5) and torch.equal(n, torch.full((4,), 8.0))
    tr = Trainer(_lm(), _tcfg(paradigm={"name": "dpo", "args": {"reference": "precomputed"}}))
    batch = {**{k: v[:8] for k, v in _prefs(16).items()}, "ref_chosen_logp": torch.full((8,), -10.0),
             "ref_rejected_logp": torch.full((8,), -10.0)}
    loss, _ = tr.paradigm.compute(tr, batch, train=False)
    assert math.isfinite(float(loss))


def test_lora_disabled_restores_adapters():
    from ki_baukasten.memory.lora import lora_disabled

    p = kb.Project.from_preset("sprachmodell_qlora")
    model = p.build()
    from ki_baukasten.memory.manager import MemoryManager

    model = MemoryManager(p.config.memory).apply_structure(model, training=True).eval()
    for m in model.modules():
        if getattr(m, "_ki_lora", False):
            nn.init.normal_(m.lora_B, std=0.1)
    x = model.example_input(2)
    with_adapters = model(x)
    with lora_disabled(model):
        base = model(x)
    assert not torch.allclose(with_adapters, base) and torch.allclose(model(x), with_adapters)


# ------------------------------------------------------------------------------------------ Merging
def _states(n=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = {"w": torch.randn(6, 6, generator=g), "b": torch.randn(6, generator=g), "n": torch.tensor(3)}
    models = [{"w": base["w"] + 0.1 * torch.randn(6, 6, generator=g), "b": base["b"] + 0.1 * torch.randn(6, generator=g),
               "n": base["n"]} for _ in range(n)]
    return base, models


def test_task_arithmetic_is_linear_in_the_task_vectors():
    base, (a, b) = _states()
    merged = merge_states("task_arithmetic", [a, b], base, scale=1.0)
    tv = task_vectors(base, [a, b])
    assert torch.allclose(merged["w"], base["w"] + tv[0]["w"] + tv[1]["w"], atol=1e-6)
    assert torch.equal(merged["n"], base["n"])
    half = merge_states("task_arithmetic", [a, b], base, weights=[0.5, 0.5])
    assert torch.allclose(half["w"], base["w"] + 0.5 * (tv[0]["w"] + tv[1]["w"]), atol=1e-6)
    assert merge_states("linear", [a, b])["w"].allclose((a["w"] + b["w"]) / 2, atol=1e-6)


def test_ties_keeps_agreeing_changes_and_drops_conflicts():
    base = {"w": torch.zeros(4)}
    a = {"w": torch.tensor([1.0, 1.0, -1.0, 0.1])}
    b = {"w": torch.tensor([1.0, -1.0, -1.0, 0.1])}
    merged = merge_ties(base, [a, b], density=1.0)
    # Position 0, 2: beide stimmen überein → Mittel; Position 1: Konflikt (Summe 0 → +); Position 3: klein, aber einig
    assert torch.allclose(merged["w"], torch.tensor([1.0, 1.0, -1.0, 0.1]))
    trimmed = merge_ties(base, [a, b], density=0.5)
    assert float(trimmed["w"][3]) == 0.0                                           # betragskleine Änderung verworfen


def test_dare_is_unbiased_in_expectation_and_deterministic():
    base = {"w": torch.zeros(20000)}
    ft = {"w": torch.ones(20000)}
    merged = merge_dare(base, [ft], drop_rate=0.9, seed=1)
    assert float(merged["w"].mean()) == pytest.approx(1.0, abs=0.05)                # Hochskalieren gleicht das Verwerfen aus
    assert float((merged["w"] == 0).float().mean()) == pytest.approx(0.9, abs=0.02)
    assert torch.equal(merged["w"], merge_dare(base, [ft], drop_rate=0.9, seed=1)["w"])
    assert not torch.equal(merged["w"], merge_dare(base, [ft], drop_rate=0.9, seed=2)["w"])
    with pytest.raises(ConfigError):
        merge_dare(base, [ft], drop_rate=1.0)


def test_slerp_endpoints_and_norm():
    torch.manual_seed(0)
    a, b = {"w": torch.randn(50)}, {"w": torch.randn(50)}
    assert torch.allclose(merge_slerp(a, b, 0.0)["w"], a["w"], atol=1e-5)
    assert torch.allclose(merge_slerp(a, b, 1.0)["w"], b["w"], atol=1e-5)
    mid = merge_slerp({"w": torch.tensor([1.0, 0.0])}, {"w": torch.tensor([0.0, 1.0])}, 0.5)["w"]
    assert float(mid.norm()) == pytest.approx(1.0, abs=1e-6)                         # Länge bleibt erhalten (linear: 0.707)
    same = merge_slerp({"w": torch.tensor([1.0, 2.0])}, {"w": torch.tensor([2.0, 4.0])}, 0.5)["w"]
    assert torch.allclose(same, torch.tensor([1.5, 3.0]), atol=1e-5)                 # parallel → linear


def test_merge_rejects_incompatible_models_and_missing_base():
    base, (a, _) = _states()
    with pytest.raises(ConfigError, match="Form"):
        check_compatible([a, {**a, "w": torch.zeros(3, 3)}])
    with pytest.raises(ConfigError, match="Gewichtsnamen"):
        check_compatible([a, {"x": torch.zeros(1)}])
    with pytest.raises(ConfigError, match="Basismodell"):
        merge_states("ties", [a], None)
    with pytest.raises(ConfigError, match="Unbekanntes"):
        merge_states("magie", [a], base)
    with pytest.raises(ConfigError, match="genau zwei"):
        merge_states("slerp", [a, a, a])


@pytest.mark.slow
def test_merge_projects_end_to_end_and_cli(tmp_path, capsys):
    base = kb.Project.from_preset("sprachmodell_mini")
    base.update({"training.epochs": 1, "training.verbose": False})
    base.train()
    base.save(tmp_path / "basis")
    paths = []
    for i in range(2):
        q = kb.Project.load(tmp_path / "basis")
        q.update({"training.epochs": 1, "training.seed": 100 + i, "training.verbose": False})
        q.train()
        q.save(tmp_path / f"ft{i}")
        paths.append(str(tmp_path / f"ft{i}"))
    from ki_baukasten.tensor.merge import merge_projects

    for method, kwargs in (("linear", {}), ("task_arithmetic", {"scale": 0.5}), ("ties", {"density": 0.3}),
                           ("dare", {"drop_rate": 0.5}), ("slerp", {"t": 0.3})):
        needs_base = method in ("task_arithmetic", "ties", "dare")
        merged = merge_projects(method, paths, base=str(tmp_path / "basis") if needs_base else None, **kwargs)
        assert math.isfinite(merged.evaluate()["val_loss"]), method
    cli(["zusammenfuehren", *paths, "--methode", "ties", "--basis", str(tmp_path / "basis"), "-o", str(tmp_path / "out")])
    assert "Zusammengeführt" in capsys.readouterr().out
    assert (tmp_path / "out" / "projekt.json").exists()
    project = kb.Project.from_preset("sprachmodell_mini")
    project.update({"training.epochs": 1, "training.verbose": False})
    project.train()
    before = [q.detach().clone() for q in project.model.parameters()]
    project.merge_with(paths[:1], method="linear")
    assert any(not torch.equal(a, b) for a, b in zip(before, project.model.parameters()))


# ------------------------------------------------------------------------------------------ Upcycling
@pytest.mark.slow
def test_upcycling_keeps_outputs_and_allows_further_training(tmp_path, capsys):
    p = kb.Project.from_preset("sprachmodell_mini")
    p.update({"training.epochs": 1, "training.verbose": False})
    p.train()
    info = upcycle_to_moe(p, num_experts=4, top_k=2, layers="1::2")
    assert info["schichten"] == [1, 3] and info["max_abweichung"] < 1e-4
    assert info["parameter_nachher"] > info["parameter_vorher"]
    kinds = [type(b.ffn).__name__ for b in p.model.blocks]
    assert kinds == ["GLUFeedForward", "MixtureOfExperts", "GLUFeedForward", "MixtureOfExperts"]
    assert p.model.blocks[1].ffn.router.weight.abs().sum() > 0                         # Router ist neu und nicht null
    p.train()
    assert math.isfinite(p.history[-1]["val_loss"])
    # Konfiguration bildet das ab: speichern und laden liefert dieselbe Architektur
    p.save(tmp_path / "moe")
    q = kb.Project.load(tmp_path / "moe")
    assert [type(b.ffn).__name__ for b in q.model.blocks] == kinds
    with pytest.raises(ConfigError, match="bereits"):
        upcycle_to_moe(p, layers="1::2")
    with pytest.raises(ConfigError, match="top_k"):
        upcycle_to_moe(kb.Project.from_preset("sprachmodell_mini"), num_experts=2, top_k=3)
    cli(["upcycling", "sprachmodell_mini", "--experten", "3", "--top-k", "1", "--schichten", "0"])
    assert "3 Experten" in capsys.readouterr().out


def test_upcycling_noise_breaks_symmetry():
    p = kb.Project.from_preset("sprachmodell_mini")
    upcycle_to_moe(p, num_experts=3, top_k=2, layers="0", noise_std=0.05)
    e = p.model.blocks[0].ffn.experts
    assert not torch.equal(e[0].up.weight, e[1].up.weight)
    plain = kb.Project.from_preset("sprachmodell_mini")
    upcycle_to_moe(plain, num_experts=3, top_k=2, layers="0")
    e = plain.model.blocks[0].ffn.experts
    assert torch.equal(e[0].up.weight, e[1].up.weight)
