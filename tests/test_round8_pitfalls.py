"""Runde 8 – Regressionstests für die Fallstricke, die der Einstellungs-Fuzzer gefunden hat.

Jeder Test entspricht einer Einstellung, die vorher mit einer kryptischen PyTorch-Meldung abstürzte, NaN erzeugte oder
stillschweigend Falsches rechnete."""

import math

import pytest
import torch

from ki_baukasten import ConfigError, Project
from ki_baukasten.core import CompositionError
from ki_baukasten.core.registry import registry
from ki_baukasten.models import build_model

LEISE = {"training.callbacks": [], "training.verbose": False, "deployment.show_after_training": False,
         "training.logging.backends": [], "training.max_steps": 2, "training.epochs": 1}


def _train(preset, **over):
    p = Project.from_preset(preset, **LEISE)
    for k, v in over.items():
        p.set(k, v)
    return p, p.train()


def test_elementwise_loss_refuses_silent_broadcasting():
    mse = registry("loss").build("mse")
    with pytest.raises(ConfigError, match="passen nicht zusammen"):
        mse(torch.randn(32, 32), torch.randn(32))                 # vorher: sinnloser Verlust ohne Fehler
    assert torch.isfinite(mse(torch.randn(8, 1), torch.randn(8)))  # [B, 1] gegen [B] bleibt erlaubt
    with pytest.raises(ConfigError, match="pooling"):
        _train("zeitreihen_lstm", **{"model.pooling": "none"})


@pytest.mark.parametrize("over", [{"model.discriminator_model": "mlp"}, {"model.generator_model": "mlp"},
                                  {"memory.param_dtype": "bfloat16"}, {"memory.param_dtype": "float64"}])
def test_gan_custom_submodels_and_pure_16bit(over):
    _, hist = _train("gan_2d", **over)
    assert hist


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_diffusion_pure_16bit(dtype):
    _, hist = _train("diffusion_2d", **{"memory.param_dtype": dtype})
    assert hist


@pytest.mark.parametrize("kernel", [2, 4, 6])
def test_cnn_even_kernel_sizes(kernel):
    m = build_model({"name": "cnn", "args": {"in_channels": 3, "output_dim": 2, "stages": [
        {"channels": 8, "kernel_size": kernel, "block_type": "residual", "stride": 2, "num_blocks": 2}]}})
    assert m(torch.randn(2, 3, 17, 16)).shape == (2, 2)


def test_drop_path_one_does_not_produce_nan():
    _, hist = _train("sprachmodell_mini", **{"model.block.drop_path": 1.0})
    assert all(math.isfinite(r["loss"]) for r in hist if "loss" in r)


def test_fusion_with_single_tensor_and_merge_shapes_are_explained():
    with pytest.raises(ConfigError, match="Modalitäten"):
        _train("bildklassifikation_cnn", model="fusion")
    with pytest.raises(ConfigError, match="gleicher Form"):
        registry("merge").build("gated", [(64,), (65,)])


def test_free_graph_follows_the_data():
    p, hist = _train("freies_netz", **{"data.n_features": 5, "data.n_classes": 6})
    assert hist and p.config.model.args.inputs[0].shape == [5]
    assert any("out_features 3 → 6" in n for n in p.notes)


def test_first_step_failure_is_explained():
    """Was kein Regelwerk vorab kennt, erklärt die Erstschritt-Diagnose – jetzt auch mit Code und Pfaden."""
    from ki_baukasten import Trainer, TrainingConfig

    model = build_model({"name": "mlp", "args": {"input_dim": 7, "output_dim": 3, "hidden_dims": [8]}})
    trainer = Trainer(model, TrainingConfig(paradigm="masked_lm", max_steps=2, verbose=False, callbacks=[]))
    with pytest.raises(CompositionError) as info:
        trainer.fit({"inputs": torch.randn(16, 7), "targets": torch.randint(0, 3, (16,))})
    text = str(info.value)
    assert "Modell: MLP" in text and "Paradigma: masked_lm" in text and "inputs:" in text
    assert info.value.code and info.value.code.startswith("KB-25") and info.value.paths and text.startswith(info.value.code)
    assert isinstance(info.value, ValueError) and info.value.__cause__ is not None   # Original bleibt erhalten


def test_known_incompatibility_is_reported_before_building():
    from ki_baukasten import IncompatibleSettingsError

    p = Project.from_preset("tabellen_klassifikation", **LEISE, **{"training.paradigm": "masked_lm"})
    issues = p.check()
    assert [i.code for i in issues] == ["KB-201"] and issues[0].path == "training.paradigm"
    with pytest.raises(IncompatibleSettingsError) as info:
        p.train()
    err = info.value
    assert err.code == "KB-201" and err.paths == ["training.paradigm"] and p.model is None    # nichts gebaut
    assert isinstance(err, CompositionError) and isinstance(err, ConfigError)                 # alte except-Stellen greifen
    p.check(apply=True)                                                                         # eindeutige Korrektur
    assert p.config.training.paradigm.name == "supervised" and not p.check()


def test_training_restores_global_numerics():
    before = (torch.are_deterministic_algorithms_enabled(), torch.get_float32_matmul_precision())
    _train("tabellen_klassifikation", **{"training.deterministic": True, "memory.matmul_precision": "medium"})
    assert (torch.are_deterministic_algorithms_enabled(), torch.get_float32_matmul_precision()) == before


def test_auto_calibration_is_skipped_for_seq2seq():
    p, hist = _train("uebersetzung_seq2seq", **{"inference.auto_calibrate": True})
    assert hist and any("Kalibrierung übersprungen" in n for n in p.notes)


def test_wrong_error_types_are_now_config_errors():
    with pytest.raises(ConfigError, match="max_tokens_per_batch"):
        _train("tabellen_klassifikation", **{"training.max_tokens_per_batch": 1})
    with pytest.raises(ConfigError, match="groups"):
        _train("tabellen_klassifikation", **{"training.validation_strategy": "gruppe"})
    with pytest.raises(ConfigError, match="num_heads"):
        _train("sprachmodell_mini", **{"model.d_model": 65})


# ================================================================================================ ältere PyTorch-Versionen
def test_fused_optimizer_falls_back_when_the_kernel_is_missing(monkeypatch):
    """PyTorch 2.3 baut AdamW(fused=True) auf der CPU, scheitert aber erst im ersten Schritt – der Probeschritt fängt das."""
    from ki_baukasten.training import optimizers as opt_mod

    class NoFusedKernel(torch.optim.AdamW):
        def step(self, closure=None):
            if self.defaults.get("fused"):
                raise NotImplementedError("Could not run 'aten::_fused_adamw_' with arguments from the 'CPU' backend.")
            return super().step(closure)

    params = [torch.nn.Parameter(torch.randn(3))]
    monkeypatch.setattr(opt_mod, "_FUSED_OK", {})
    assert not opt_mod._fused_works(NoFusedKernel, params, {"lr": 0.1})
    automatic = opt_mod._fast(NoFusedKernel, None, params, lr=0.1)
    assert not automatic.defaults.get("fused")
    params[0].grad = torch.ones(3)
    automatic.step()                                                     # rechnet mit der Ersatz-Ausführung
    with pytest.raises(ConfigError, match="fused"):
        opt_mod._fast(NoFusedKernel, None, params, lr=0.1, fused=True)   # ausdrücklich gewünscht → klare Meldung


def test_export_scope_marks_exports_for_older_torch_versions():
    from ki_baukasten.core.runtime import export_scope, is_exporting

    assert not is_exporting()
    with export_scope():
        assert is_exporting()
    assert not is_exporting()


def test_techniques_needing_a_missing_optimizer_are_not_offered(monkeypatch):
    """PyTorch 2.3/2.4 kennen kein torch.optim.Adafactor – die Technik darf dann nicht 'an'-schaltbar sein."""
    import dataclasses

    from ki_baukasten import techniques

    unavailable = techniques._optimizer_available("gibt_es_nicht")
    catalog = [dataclasses.replace(t, applies=unavailable) if t.key == "adafactor" else t for t in techniques.CATALOG]
    monkeypatch.setattr(techniques, "CATALOG", catalog)
    monkeypatch.setattr(techniques, "BY_KEY", {t.key: t for t in catalog})
    p = Project.from_preset("tabellen_klassifikation")
    assert next(r.status for r in p.techniques() if r.technique.key == "adafactor") == "nicht_anwendbar"


def test_dynamic_export_without_dim_auto(monkeypatch, tmp_path):
    """PyTorch < 2.5 kennt kein Dim.AUTO: früher fiel der Export still auf feste Formen zurück, jetzt benannte Achsen."""
    from ki_baukasten.analysis.export import export_model

    monkeypatch.delattr(torch.export.Dim, "AUTO", raising=False)          # unter PyTorch < 2.5 ohnehin nicht da
    torch.manual_seed(0)
    model = build_model({"name": "transformer", "args": {"vocab_size": 40, "d_model": 32, "n_layers": 2,
                                                         "max_seq_len": 64}}).eval()
    path, report = export_model(model, tmp_path / "modell", "export", example=torch.randint(0, 40, (1, 16)),
                                return_report=True)
    y = torch.randint(0, 40, (3, 21))                        # andere Batchgröße und Länge als beim Export
    with torch.no_grad():
        assert torch.allclose(torch.export.load(str(path)).module()(y), model(y), atol=1e-5)
    assert not any("nicht möglich" in n for n in report.notes)
