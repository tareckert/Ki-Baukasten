"""Runde 7 / D: kalibrierte Quantisierung (GPTQ, AWQ, Clip-Suche, ternär) und gemischte Bitbreiten."""

import copy
import math

import pytest
import torch
from torch import nn

import ki_baukasten as kb
from ki_baukasten.core import ConfigError
from ki_baukasten.memory.quant import QuantLinear, dequantize_weight, quantize_model, quantize_weight
from ki_baukasten.memory.quant_extra import (
    _dequant_ints, allocate_bits, awq_search, clip_quantize, collect_stats, gptq_quantize, layer_error,
    layer_sensitivity, pack_ints, quantize_calibrated, quantize_mixed, rtn_quantize, ternary_quantize,
)
from ki_baukasten.memory.resources import weights_bytes
from ki_baukasten.ui.cli import main as cli


def correlated_inputs(n=2048, d=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, 8, generator=g)
    mix = torch.randn(8, d, generator=g)
    return base @ mix + 0.3 * torch.randn(n, d, generator=g)


@pytest.mark.parametrize("fmt", ["int8", "int4"])
@pytest.mark.parametrize("group", [None, 16, 24])
def test_pack_ints_matches_the_reference_layout(fmt, group):
    w = torch.randn(10, 50)
    ref = quantize_weight(w, fmt, group)
    q, sc = rtn_quantize(w, fmt, group)
    mine = pack_ints(q, sc, fmt, group, tuple(w.shape))
    assert torch.equal(mine["qweight"], ref["qweight"]) and torch.allclose(mine["scales"].float(), ref["scales"].float())
    assert int(mine["pad"]) == int(ref["pad"])
    deq = dequantize_weight(mine["qweight"], mine["scales"], fmt, tuple(w.shape), int(mine["pad"]), torch.float32)
    assert torch.allclose(deq, _dequant_ints(q, sc, group, 50), atol=1e-3)


def test_ternary_format_has_three_levels_and_roundtrips():
    w = torch.randn(12, 40)
    q, sc = ternary_quantize(w, 20)
    assert set(q.unique().tolist()) <= {-1.0, 0.0, 1.0}
    packed = pack_ints(q, sc, "ternary", 20, tuple(w.shape))
    assert packed["qweight"].shape[-1] == 5                                  # 20 Werte → 5 Bytes
    deq = dequantize_weight(packed["qweight"], packed["scales"], "ternary", tuple(w.shape), int(packed["pad"]), torch.float32)
    assert torch.allclose(deq, _dequant_ints(q, sc, 20, 40), atol=1e-3)
    ref = quantize_weight(w, "ternary", 20)
    assert torch.equal(ref["qweight"], packed["qweight"])                    # derselbe Weg wie das Standardformat
    lin = nn.Linear(40, 12)
    from ki_baukasten.memory.quant_extra import make_quant_linear

    ql = make_quant_linear(lin, packed, "ternary", 20)
    assert ql(torch.randn(3, 40)).shape == (3, 12) and ql.nbytes() < 12 * 40


def test_clip_search_never_loses_to_rtn_and_wins_on_heavy_tails():
    torch.manual_seed(0)
    w = torch.randn(64, 128)
    w[:, ::37] *= 8.0                                                       # Ausreißer-Spalten dehnen die Skala
    rq, rs = rtn_quantize(w, "int4", 32)
    cq, cs = clip_quantize(w, "int4", 32, p=2.0)
    err = lambda q, s: float((w - _dequant_ints(q, s, 32, 128)).square().sum())   # noqa: E731
    assert err(cq, cs) <= err(rq, rs) + 1e-6 and err(cq, cs) < err(rq, rs) * 0.99


def test_gptq_without_input_correlation_equals_rtn():
    torch.manual_seed(1)
    w = torch.randn(16, 64)
    q, sc = gptq_quantize(w, torch.eye(64), "int4", 32, percdamp=0.0)
    rq, rs = rtn_quantize(w, "int4", 32)
    assert torch.equal(q, rq) and torch.allclose(sc, rs, atol=1e-6)


@pytest.mark.parametrize("group", [None, 32])
def test_gptq_beats_rtn_on_correlated_inputs(group):
    torch.manual_seed(2)
    w = torch.randn(48, 64)
    x = correlated_inputs()
    h = 2 * x.T @ x / len(x)
    q, sc = gptq_quantize(w, h, "int4", group)
    rq, rs = rtn_quantize(w, "int4", group)
    e_gptq = layer_error(w, _dequant_ints(q, sc, group, 64), x)
    e_rtn = layer_error(w, _dequant_ints(rq, rs, group, 64), x)
    assert e_gptq < e_rtn * 0.9, (e_gptq, e_rtn)


def test_gptq_actorder_is_consistent():
    torch.manual_seed(3)
    w = torch.randn(24, 64)
    x = correlated_inputs(d=64)
    h = 2 * x.T @ x / len(x)
    q, sc = gptq_quantize(w, h, "int4", 32, actorder=True)
    assert q.shape == w.shape and sc.shape == (24, 2)
    deq = _dequant_ints(q, sc, 32, 64)
    assert layer_error(w, deq, x) < 0.2                                     # plausibler 4-Bit-Fehler


def test_awq_protects_channels_with_large_activations():
    torch.manual_seed(4)
    w = torch.randn(32, 64)
    x = torch.randn(1024, 64)
    x[:, :4] *= 30.0                                                         # vier „wichtige“ Eingangskanäle
    from ki_baukasten.memory.quant_extra import LayerStats

    st = LayerStats()
    st.add(x, 512, with_hessian=False)
    s, alpha = awq_search(w, st, "int4", 32)
    assert s[:4].min() > s[4:].max() and float(alpha) > 0
    rq, rs = rtn_quantize(w, "int4", 32)
    aq, asc = rtn_quantize(w * s, "int4", 32)
    e_rtn = layer_error(w, _dequant_ints(rq, rs, 32, 64), x)
    e_awq = layer_error(w, _dequant_ints(aq, asc, 32, 64) / s, x)
    assert e_awq < e_rtn


def _trained_lm():
    torch.manual_seed(0)
    p = kb.Project.from_preset("sprachmodell_mini")
    p.update({"training.epochs": 3, "training.verbose": False})
    p.train()
    data = p.data().train["inputs"]
    cal = [{"inputs": data[i:i + 16]} for i in range(0, 48, 16)]
    return p, cal


def _loss(model, project):
    from ki_baukasten.compress.methods import calibration_loss

    data = project.data().train["inputs"]
    model.eval()
    with torch.no_grad():
        return sum(float(calibration_loss(model, {"inputs": data[i:i + 32]})) for i in range(64, 160, 32)) / 3


@pytest.fixture(scope="module")
def lm():
    return _trained_lm()


@pytest.mark.slow
def test_calibrated_methods_keep_the_model_usable(lm):
    p, cal = lm
    base = _loss(p.model, p)
    for method in ("rtn", "clip", "gptq", "awq"):
        m = copy.deepcopy(p.model)
        rep = quantize_calibrated(m, method, cal, "int8", 32)
        quant = [x for x in m.modules() if isinstance(x, QuantLinear)]
        assert quant and not any(type(x) is nn.Linear and n != "lm_head" for n, x in m.named_modules())
        assert _loss(m, p) < base + 0.05 and rep["mittlerer_fehler"] < 1e-2, method
    m = copy.deepcopy(p.model)
    rep = quantize_calibrated(m, "gptq", cal, "int4", 32)
    assert rep["bits_pro_gewicht"] == 4 and all(v["fehler"] < 0.2 for v in rep["schichten"].values())
    assert _loss(m, p) < base + 0.5


def test_gptq_is_better_than_rtn_on_a_real_model(lm):
    p, cal = lm
    errors = {}
    for method in ("rtn", "gptq"):
        m = copy.deepcopy(p.model)
        errors[method] = quantize_calibrated(m, method, cal, "int4", 32)["mittlerer_fehler"]
    assert errors["gptq"] < errors["rtn"]


def test_awq_state_dict_roundtrip_restores_input_scales(lm):
    p, cal = lm
    m = copy.deepcopy(p.model)
    quantize_calibrated(m, "awq", cal, "int4", 32)
    scaled = [n for n, x in m.named_modules() if isinstance(x, QuantLinear) and x.input_scale is not None]
    assert scaled
    state = {k: v.clone() for k, v in m.state_dict().items()}
    fresh = copy.deepcopy(p.model)
    quantize_model(fresh, "int4", 32, "lm_head")                              # Gerüst ohne AWQ-Skalen
    assert all(x.input_scale is None for x in fresh.modules() if isinstance(x, QuantLinear))
    fresh.load_state_dict(state)
    probe = p.model.example_input(2)
    m.eval(), fresh.eval()
    with torch.no_grad():
        assert torch.allclose(m(probe), fresh(probe), atol=1e-5)
    assert all(fresh.get_submodule(n).input_scale is not None for n in scaled)


def test_dequantize_matches_forward_with_input_scale(lm):
    p, cal = lm
    m = copy.deepcopy(p.model)
    quantize_calibrated(m, "awq", cal, "int4", 32)
    layer = next(x for x in m.modules() if isinstance(x, QuantLinear) and x.input_scale is not None)
    x = torch.randn(5, layer.in_features)
    expected = torch.nn.functional.linear(x, layer.dequantize(), layer.bias)
    assert torch.allclose(layer(x), expected, atol=1e-4)


def test_requirements_and_errors(lm):
    p, cal = lm
    with pytest.raises(ConfigError, match="Kalibrierungsdaten"):
        quantize_calibrated(copy.deepcopy(p.model), "gptq", None, "int4", 32)
    with pytest.raises(ConfigError, match="Unbekanntes"):
        quantize_calibrated(copy.deepcopy(p.model), "magie", cal)
    with pytest.raises(ConfigError, match="Keine passende"):
        quantize_calibrated(nn.Sequential(nn.ReLU()), "rtn")
    with pytest.raises(ConfigError, match="int4 und int8"):
        gptq_quantize(torch.randn(4, 8), torch.eye(8), "nf4")


@pytest.mark.slow
def test_sensitivity_allocation_and_mixed_quantization(lm):
    p, cal = lm
    sens = layer_sensitivity(p.model, cal, "int4", 32)
    assert sens and all(v >= 0 for v in sens.values())
    plan = allocate_bits(p.model, sens, target_bits=6.0)
    sizes = {n: p.model.get_submodule(n).weight.numel() for n in plan}
    avg = sum({"int8": 8, "int4": 4}[f] * sizes[n] for n, f in plan.items()) / sum(sizes.values())
    assert avg <= 6.0 + 1e-9 and set(plan.values()) == {"int8", "int4"}
    top = sorted(sens, key=lambda n: sens[n] / sizes[n], reverse=True)[0]
    assert plan[top] == "int8"                                               # empfindlichste Schicht bekommt die meisten Bits
    assert set(allocate_bits(p.model, sens, 4.0).values()) == {"int4"}
    assert set(allocate_bits(p.model, sens, 8.0).values()) == {"int8"}
    m = copy.deepcopy(p.model)
    rep = quantize_mixed(m, cal, target_bits=5.0, method="rtn", group_size=32)
    assert 4.0 <= rep["bits_pro_gewicht"] <= 5.0 + 1e-6 and set(rep["plan"].values()) <= {"int8", "int4"}
    formats = {x.fmt for x in m.modules() if isinstance(x, QuantLinear)}
    assert formats == set(rep["plan"].values())
    assert weights_bytes(m) < weights_bytes(p.model) / 3


@pytest.mark.slow
def test_compression_steps_save_and_load(lm, tmp_path):
    p, _ = lm
    q = kb.Project.load(_save(p, tmp_path / "orig"))
    q.compress([{"name": "quantize", "args": {"method": "gptq", "format": "int4", "group_size": 32}}],
               calibration_batches=3)
    assert "gptq" in str(q.last_compression)
    probe = q._ensure_model().example_input(2)
    q.model.eval()
    with torch.no_grad():
        before = q.model(probe)
    again = kb.Project.load(q.save(tmp_path / "quant"))
    again.model.eval()
    with torch.no_grad():
        assert torch.allclose(again.model(probe), before, atol=1e-5)
    assert any(isinstance(x, QuantLinear) for x in again.model.modules())
    mixed = kb.Project.load(_save(p, tmp_path / "orig2"))
    mixed.quantize(method="rtn", mixed_bits=5.0, group_size=32, calibration_batches=3)
    fmts = {x.fmt for x in mixed.model.modules() if isinstance(x, QuantLinear)}
    assert fmts == {"int8", "int4"}
    restored = kb.Project.load(mixed.save(tmp_path / "mixed"))
    assert {x.fmt for x in restored.model.modules() if isinstance(x, QuantLinear)} == fmts
    ternary = kb.Project.load(_save(p, tmp_path / "orig3"))
    ternary.compress([{"name": "quantize", "args": {"method": "rtn", "format": "ternary", "group_size": 32}}], calibration_batches=1)
    assert {x.fmt for x in ternary.model.modules() if isinstance(x, QuantLinear)} == {"ternary"}
    assert math.isfinite(_loss(kb.Project.load(ternary.save(tmp_path / "tern")).model, p))


def _save(project, path):
    return project.save(path)


@pytest.mark.slow
def test_cli_quantize(tmp_path, capsys):
    base = kb.Project.from_preset("sprachmodell_mini")
    base.update({"training.epochs": 1, "training.verbose": False})
    base.train()
    base.save(tmp_path / "lm")
    cli(["quantisieren", str(tmp_path / "lm"), "--methode", "gptq", "--format", "int4", "--gruppe", "32",
         "--kalibrierung", "2", "--speichern", str(tmp_path / "q")])
    out = capsys.readouterr().out
    assert "gptq" in out and (tmp_path / "q" / "projekt.json").exists()


def test_collect_stats_counts_rows_and_builds_hessian(lm):
    p, cal = lm
    names = ["blocks.0.mixer.attn.q_proj", "blocks.0.ffn.up"]
    stats = collect_stats(p.model, names, cal)
    rows = sum(b["inputs"].numel() for b in cal)
    assert all(s.rows == rows for s in stats.values())
    h = stats[names[0]].h()
    assert h.shape == (128, 128) and torch.allclose(h, h.T, atol=1e-3) and torch.linalg.eigvalsh(h).min() > -1e-3
