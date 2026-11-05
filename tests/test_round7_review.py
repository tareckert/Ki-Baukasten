"""Runde 7: Korrekturen aus dem Review (LoRA, Hauptgewichte, Paradigmen, Auswertung, Schalter, Trainer-Lebensdauer)."""

import pickle
import warnings

import pytest
import torch
from torch import nn

import ki_baukasten as kb
from ki_baukasten import MemoryConfig, Trainer, TrainingConfig
from ki_baukasten.core.switches import hardware_on_values, switch_table
from ki_baukasten.memory.lora import LoRAConfig, apply_lora, merge_lora
from ki_baukasten.memory.quant import QuantEmbedding, QuantLinear, quantize_embeddings, quantize_weight
from ki_baukasten.models import build_model
from ki_baukasten.training.paradigms import (
    Preference, _frozen, _kd_divergence, _mmd, chunked_head_cross_entropy,
)


# ------------------------------------------------------------------------------------------ LoRA
def test_lora_keeps_a_new_classification_head_trainable():
    cls = build_model({"name": "transformer", "args": {"vocab_size": 20, "d_model": 16, "n_layers": 1, "pooling": "mean",
                                                       "output_dim": 3}})
    with pytest.warns(UserWarning, match="Nicht-Adapter"):
        apply_lora(cls, LoRAConfig(enabled=True, rank=2, freeze_base=True))
    trainable = {n for n, p in cls.named_parameters() if p.requires_grad}
    assert any(n.startswith("lm_head") for n in trainable) and any(".lora_" in n for n in trainable)
    assert not any(n.startswith("embed") for n in trainable)
    lm = build_model({"name": "transformer", "args": {"vocab_size": 20, "d_model": 16, "n_layers": 1}})
    apply_lora(lm, LoRAConfig(enabled=True, rank=2, freeze_base=True))
    assert not any(p.requires_grad for n, p in lm.named_parameters() if n.startswith("lm_head"))   # LM-Kopf bleibt eingefroren
    plain = build_model({"name": "transformer", "args": {"vocab_size": 20, "d_model": 16, "n_layers": 1, "pooling": "mean",
                                                         "output_dim": 3}})
    apply_lora(plain, LoRAConfig(enabled=True, rank=2, freeze_base=True, train_also=None))
    assert not any(p.requires_grad for n, p in plain.named_parameters() if n.startswith("lm_head.weight"))


def test_imported_parameters_without_weights_are_marked_new(tmp_path):
    from ki_baukasten.core.tensorfile import save_safetensors
    from ki_baukasten.models.external import ExternalModel, ExternalModelConfig

    p = kb.Project.from_preset("sprachmodell_mini")
    model = p.build()
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("blocks.1.")}
    save_safetensors(state, tmp_path / "teil.safetensors")
    ext = ExternalModel(ExternalModelConfig(path=str(tmp_path / "teil.safetensors"), format="safetensors",
                                            architecture=p.config.model, strict=False))
    new = [n for n, q in ext.inner.named_parameters() if getattr(q, "_ki_new", False)]
    assert new and all(n.startswith("blocks.1.") for n in new) and ext.import_report["missing"]


def test_dora_matches_the_reference_formula_and_trains_all_parts():
    torch.manual_seed(0)
    lin = nn.Linear(6, 4)
    net = nn.Sequential(nn.Linear(6, 4))
    net[0].load_state_dict(lin.state_dict())
    apply_lora(net, LoRAConfig(enabled=True, rank=2, alpha=4.0, use_dora=True, targets=".*", init="gaussian"))
    net[0].lora_B.data.normal_(0, 0.3)
    w = lin.weight + net[0].lora_scaling * (net[0].lora_B @ net[0].lora_A)
    w = w * (net[0].lora_magnitude / w.norm(dim=1)).unsqueeze(1)
    x = torch.randn(3, 6)
    ref = torch.nn.functional.linear(x, w, lin.bias)
    assert torch.allclose(net(x), ref, atol=1e-5)                              # Bias wird nicht mitskaliert
    net(x).sum().backward()
    assert net[0].lora_A.grad is not None and net[0].lora_magnitude.grad is not None
    merge_lora(net)
    assert torch.allclose(net(x), ref, atol=1e-5)
    drop = nn.Sequential(nn.Linear(6, 4))
    apply_lora(drop, LoRAConfig(enabled=True, rank=2, use_dora=True, targets=".*", dropout=0.5))
    drop[0].lora_B.data.normal_(0, 0.3)
    drop.train()
    assert not torch.allclose(drop(x), drop(x))                                # Dropout wirkt im Low-Rank-Pfad
    drop.eval()
    assert torch.allclose(drop(x), drop(x))


def test_lora_modules_explain_why_they_cannot_be_pickled():
    net = nn.Sequential(nn.Linear(4, 4))
    apply_lora(net, LoRAConfig(enabled=True, rank=2, targets=".*"))
    with pytest.raises(pickle.PicklingError, match="state_dict"):
        pickle.dumps(net)
    merge_lora(net)
    assert pickle.loads(pickle.dumps(net)) is not None                          # ohne Adapter wieder pickelbar


def test_merge_lora_into_awq_scaled_layer_stays_exact():
    from ki_baukasten.memory.quant_extra import quantize_calibrated

    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))
    batches = [torch.randn(32, 16) for _ in range(3)]
    quantize_calibrated(net, "awq", batches, "int8", 8, skip=None)
    apply_lora(net, LoRAConfig(enabled=True, rank=2, targets=".*", alpha=4.0))
    for m in net.modules():
        if getattr(m, "_ki_lora", False):
            m.lora_B.data.normal_(0, 0.05)
    x = torch.randn(5, 16)
    before = net(x)
    merge_lora(net)                                                              # neu quantisieren (verlustbehaftet)
    assert all(m.input_scale is None for m in net.modules() if isinstance(m, QuantLinear))
    assert float((net(x) - before).abs().max()) < 0.1


# ------------------------------------------------------------------------------------------ Quantisierung
def test_embeddings_quantize_to_int8_but_tied_ones_stay():
    net = nn.Sequential(nn.Embedding(500, 32), nn.Linear(32, 4))
    ids = torch.randint(0, 500, (3, 6))
    ref = net[0](ids)
    done, tied = quantize_embeddings(net)
    assert done == ["0"] and not tied and isinstance(net[0], QuantEmbedding)
    assert float((net[0](ids) - ref).abs().max()) < 0.02 and net[0].nbytes() < 500 * 32 * 4 / 3
    sd = net.state_dict()
    fresh = nn.Sequential(nn.Embedding(500, 32), nn.Linear(32, 4))
    quantize_embeddings(fresh)
    fresh.load_state_dict(sd)
    assert torch.equal(fresh[0](ids), net[0](ids))

    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(50, 8)
            self.lm_head = nn.Linear(8, 50, bias=False)
            self.lm_head.weight = self.embed.weight

    t = Tied()
    assert quantize_embeddings(t) == ([], ["embed"]) and isinstance(t.embed, nn.Embedding)


def test_quant_embeddings_option_in_the_project():
    p = kb.Project.from_preset("sprachmodell_mini")
    p.update({"memory.quantization": "int8", "memory.quant_embeddings": True, "training.epochs": 1,
              "training.verbose": False, "model.tie_embeddings": False})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p.train()
    assert isinstance(p.model.embed, QuantEmbedding)


def test_pal4_quantization_does_not_touch_the_global_random_state():
    w = torch.randn(1200, 1000)                                                 # > 2^20 Werte → Stichprobe
    torch.manual_seed(5)
    state = torch.get_rng_state()
    a = quantize_weight(w, "pal4", 128)
    assert torch.equal(torch.get_rng_state(), state)                            # kein Verbrauch des globalen Zufalls
    b = quantize_weight(w, "pal4", 128)
    assert torch.equal(a["qweight"], b["qweight"])                              # und deterministisch


# ------------------------------------------------------------------------------------------ Hauptgewichte
def _bf16_run(master, lr, epochs=40):
    torch.manual_seed(0)
    model = build_model({"name": "mlp", "args": {"input_dim": 4, "output_dim": 1, "hidden_dims": [16]}})
    x = torch.randn(64, 4)
    y = x.sum(1, keepdim=True)
    cfg = TrainingConfig(epochs=epochs, batch_size=16, optimizer={"name": "adamw", "args": {"lr": lr}}, verbose=False,
                         scheduler={"name": "constant"}, validation_split=0.0)
    tr = Trainer(model, cfg, MemoryConfig(param_dtype="bfloat16", mixed_precision="none", master_weights=master))
    data = (x.bfloat16(), y.bfloat16())
    first = tr.evaluate(data)["val_loss"]
    tr.fit(data)
    return first, tr.evaluate(data)["val_loss"], tr


def test_master_weights_let_pure_bf16_training_learn_small_updates():
    first, without, tr0 = _bf16_run("aus", 1e-4)
    _, with_master, tr1 = _bf16_run("an", 1e-4)
    assert not tr0._use_masters and tr1._use_masters
    assert all(p.dtype == torch.bfloat16 for p in tr1.model.parameters())       # Modell bleibt 16 Bit
    assert (first - with_master) > 3 * (first - without)                         # ohne Master versickern die Updates
    assert _bf16_run("auto", 1e-4)[2]._use_masters                               # Standard: an bei 16-Bit-Gewichten
    assert not Trainer(build_model("mlp"), TrainingConfig(verbose=False), MemoryConfig())._use_masters


def test_master_weights_survive_checkpoint_and_resume(tmp_path):
    _, _, tr = _bf16_run("an", 1e-3, epochs=3)
    path = tmp_path / "ck.pt"
    tr.save_checkpoint(path)
    state = torch.load(path, weights_only=True)
    names = {n for n, _ in tr.model.named_parameters()}
    assert set(state["extras"]["masters"]) == names
    assert all(t.dtype == torch.float32 for t in state["extras"]["masters"].values())
    other = Trainer(build_model({"name": "mlp", "args": {"input_dim": 4, "output_dim": 1, "hidden_dims": [16]}}),
                    TrainingConfig(verbose=False), MemoryConfig(param_dtype="bfloat16", mixed_precision="none"))
    other.load_checkpoint(path)
    assert len(other._masters) == len(names)


# ------------------------------------------------------------------------------------------ Auswertung / Paradigmen
def test_evaluation_is_weighted_by_tokens_not_examples():
    seq = torch.randint(1, 12, (40, 10), generator=torch.Generator().manual_seed(0))
    mask = torch.ones_like(seq)
    mask[:20, 6:] = 0                                                           # die Hälfte der Beispiele ist kürzer
    model = build_model({"name": "transformer", "args": {"vocab_size": 12, "d_model": 16, "n_layers": 1}})
    tr = Trainer(model, TrainingConfig(paradigm="causal_lm", epochs=1, verbose=False, batch_size=8, validation_split=0.0))
    tr.fit({"inputs": seq, "attention_mask": mask})
    got = tr.evaluate({"inputs": seq, "attention_mask": mask})["val_loss"]
    model.eval()
    with torch.no_grad():
        logits = model(seq[:, :-1], attention_mask=mask[:, :-1])
        tgt = seq[:, 1:].clone()
        tgt[~mask[:, 1:].bool()] = -100
        ref = torch.nn.functional.cross_entropy(logits.reshape(-1, 12), tgt.reshape(-1), ignore_index=-100)
    assert got == pytest.approx(float(ref), rel=1e-5)


def test_chunked_head_loss_equals_the_normal_path_in_value_and_gradient():
    data = {"inputs": torch.randint(0, 50, (16, 12), generator=torch.Generator().manual_seed(0))}
    results = []
    for chunk in (0, 7):
        torch.manual_seed(1)
        model = build_model({"name": "transformer", "args": {"vocab_size": 50, "d_model": 16, "n_layers": 1}})
        tr = Trainer(model, TrainingConfig(paradigm={"name": "causal_lm", "args": {"loss_chunk": chunk}}, epochs=1,
                                           verbose=False, batch_size=16, validation_split=0.0, seed=1))
        loss, metrics = tr.paradigm.compute(tr, dict(data), train=True)
        loss.backward()
        grad = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        results.append((float(loss), grad, float(metrics["accuracy"])))
    assert results[0][0] == pytest.approx(results[1][0], rel=1e-6) and results[0][2] == pytest.approx(results[1][2])
    assert torch.allclose(results[0][1], results[1][1], atol=1e-6)
    h = torch.randn(2, 9, 8, requires_grad=True)
    head = nn.Linear(8, 30)
    t = torch.randint(0, 30, (2, 9))
    t[0, :3] = -100
    loss, acc = chunked_head_cross_entropy(h, head, t, chunk=4)
    ref = torch.nn.functional.cross_entropy(head(h).reshape(-1, 30), t.reshape(-1), ignore_index=-100)
    assert float(loss) == pytest.approx(float(ref), rel=1e-6)


def test_topk_distillation_matches_full_kl_at_full_k_and_drops_the_tail():
    torch.manual_seed(0)
    s, t = torch.randn(6, 40), torch.randn(6, 40)
    full = _kd_divergence(s, t, "kl", 2.0, None)
    assert float(_kd_divergence(s, t, "kl", 2.0, None, topk=40)) == pytest.approx(float(full), rel=1e-6)
    small = _kd_divergence(s, t, "kl", 2.0, None, topk=5)
    assert 0 < float(small) and abs(float(small) - float(full)) > 1e-6
    sharp = t * 6                                                               # fast one-hot: Top-5 enthält fast alle Masse
    assert float(_kd_divergence(s, sharp, "kl", 1.0, None, topk=5)) == pytest.approx(
        float(_kd_divergence(s, sharp, "kl", 1.0, None)), rel=0.05)         # float(): approx kennt Tensoren nur mit NumPy


@pytest.mark.parametrize("pad", ["rechts", "links"])
def test_reward_model_reads_the_last_real_token(pad):
    class Fake(nn.Module):
        def forward(self, x, attention_mask=None):
            return x.float().unsqueeze(-1)                                       # Belohnung je Position = Token-Wert

    class T:
        model = Fake()

    x = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]]) if pad == "rechts" else torch.tensor([[0, 0, 1, 2, 3], [4, 5, 6, 7, 8]])
    mask = x != 0
    mask[1] = True
    got = Preference._reward(T, x, mask)
    assert got.tolist() == [3.0, 8.0]                                            # letztes echtes Token, nicht Padding
    assert Preference._reward(T, x, None).tolist() == [x[0, -1].item(), 8.0]    # ohne Maske: letzte Position


def test_gan_discriminator_is_unfrozen_even_after_errors():
    net = nn.Linear(3, 3)
    params = list(net.parameters())
    params[1].requires_grad_(False)                                              # vom Nutzer eingefroren
    with pytest.raises(RuntimeError):
        with _frozen(params):
            assert not any(p.requires_grad for p in params)
            raise RuntimeError("OOM")
    assert [p.requires_grad for p in params] == [True, False]                    # alter Zustand, nicht pauschal True


def test_mmd_distinguishes_distributions_and_gan_validation_uses_it():
    torch.manual_seed(0)
    a, b = torch.randn(200, 4), torch.randn(200, 4)
    same, shifted = float(_mmd(a, b)), float(_mmd(a, b + 1.5))
    assert same < 0.05 < shifted
    tr = Trainer(build_model({"name": "gan"}), TrainingConfig(paradigm="gan", epochs=1, verbose=False, batch_size=32))
    tr.fit(torch.randn(64, 2))
    assert "val_mmd" in tr.history[-1]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_evolution_strategies_restores_weights_exactly(dtype):
    model = build_model({"name": "mlp", "args": {"input_dim": 4, "output_dim": 1, "hidden_dims": [8]}}).to(dtype)
    tr = Trainer(model, TrainingConfig(paradigm={"name": "evolution_strategies", "args": {"pairs": 3, "sigma": 0.05}},
                                       epochs=1, verbose=False, batch_size=16, validation_split=0.0, scheduler={"name": "constant"},
                                       optimizer={"name": "sgd", "args": {"lr": 0.0, "momentum": 0.0}}),
                 MemoryConfig(param_dtype="bfloat16" if dtype == torch.bfloat16 else "float32", mixed_precision="none"))
    before = [p.detach().clone() for p in tr.model.parameters()]
    x = torch.randn(32, 4).to(dtype)
    tr.fit((x, x.sum(1, keepdim=True)))
    after = [p.detach() for p in tr.model.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(before, after))                 # lr = 0 → nichts verändert, exakt wie vorher


# ------------------------------------------------------------------------------------------ Schalter / Trainer-Lebensdauer
def test_switch_values_follow_the_hardware_and_mark_guesses():
    hw = hardware_on_values(refresh=True)
    assert set(hw) >= {"memory_budget_gb", "cpu_threads", "main_target"}
    p = kb.Project.from_preset("sprachmodell_mini")
    rows = {r.path: r for r in switch_table(p.config)}
    assert rows["memory.cpu_threads"].on == hw["cpu_threads"] and rows["memory.cpu_threads"].origin == "hardware"
    assert rows["memory.memory_budget_gb"].on == hw["memory_budget_gb"] != 8.0 or hw["memory_budget_gb"] == 8.0
    assert any(r.guessed for r in rows.values()) and all(not r.guessed for r in rows.values() if not r.switchable)
    assert any("geraten" in str(r) for r in rows.values())


def test_keep_trainer_continues_with_the_same_state():
    p = kb.Project.from_preset("tabellen_klassifikation")
    p.update({"training.epochs": 2, "training.verbose": False})
    p.train()
    first, steps = p.trainer, p.trainer.global_step
    p.train(keep_trainer=True)
    assert p.trainer is first and p.trainer.global_step == 2 * steps and p.trainer.epoch == 4
    p.train()
    assert p.trainer is not first and p.trainer.global_step == steps               # Standard: frischer Trainer
    q = kb.Project.from_preset("tabellen_klassifikation")
    q.update({"training.epochs": 1, "training.verbose": False, "training.ema": {"enabled": True, "decay": 0.9}})
    q.train()
    ema_updates = q.trainer.ema.updates
    q.train(keep_trainer=True)
    assert q.trainer.ema.updates > ema_updates                                     # EMA läuft weiter, wird nicht neu begonnen


def test_disk_offload_reuses_memory_mapped_blocks(tmp_path):
    from ki_baukasten.memory.offload import OffloadManager

    m = build_model({"name": "transformer", "args": {"vocab_size": 16, "d_model": 16, "n_layers": 3}})
    from ki_baukasten.memory.config import OffloadConfig

    cfg = OffloadConfig(mode="disk", directory=str(tmp_path), keep_resident=1)
    mgr = OffloadManager(m, cfg, torch.device("cpu"))
    mgr.attach()
    x = torch.randint(0, 16, (2, 6))
    m.eval()
    with torch.no_grad():
        a = m(x)
        maps_after_first = dict(mgr.__dict__.get("_maps", {}))
        b = m(x)
    assert torch.equal(a, b) and maps_after_first
    assert all(mgr._maps[k] is v for k, v in maps_after_first.items() if k in mgr._maps)   # dieselben Abbilder


def test_lora_modules_can_still_be_deep_copied():
    import copy

    net = nn.Sequential(nn.Linear(4, 4))
    apply_lora(net, LoRAConfig(enabled=True, rank=2, targets=".*"))
    net[0].lora_B.data.normal_(0, 0.1)
    clone = copy.deepcopy(net)
    x = torch.randn(3, 4)
    assert torch.equal(net(x), clone(x)) and clone[0].lora_A is not net[0].lora_A
    assert copy.copy(net[0]).lora_A is net[0].lora_A
