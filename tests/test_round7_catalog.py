"""Runde 7 / B: Tensor-Dateien, Modellkatalog, Hardware- und Ressourcenplan, Kompatibilität, Präzision, Doctor."""

import json
import struct

import pytest
import torch

import ki_baukasten as kb
from ki_baukasten.analysis.compat import apply_fixes, check_compat, format_issues
from ki_baukasten.analysis.doctor import exit_code, format_findings, run_doctor
from ki_baukasten.core.catalog import inspect_model, scan_models
from ki_baukasten.core.safeio import atomic_save, ensure_space, estimate_bytes
from ki_baukasten.core.tensorfile import (
    GGML_TYPES, TensorFileError, load_safetensors, read_gguf, read_safetensors_header, save_safetensors,
)
from ki_baukasten.memory.hardware import HardwareInfo, detect, report_text
from ki_baukasten.memory.manager import MemoryManager
from ki_baukasten.memory.precision import RECIPES, apply_recipe, engaged_report, fp32_islands, recommend_recipe
from ki_baukasten.memory.resources import kv_profile, plan_from_catalog, plan_inference, weights_bytes
from ki_baukasten.ui.cli import main as cli


# ------------------------------------------------------------------------------------------ Hilfen
def write_gguf(path, meta: dict, tensors: list[tuple[str, tuple[int, ...], int, bytes]], align: int = 32) -> None:
    """Minimaler GGUF-Schreiber (nur für Tests)."""
    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def kv(key: str, value) -> bytes:
        out = s(key)
        if isinstance(value, bool):
            return out + struct.pack("<I?", 7, value)
        if isinstance(value, int):
            return out + struct.pack("<II", 4, value)
        if isinstance(value, str):
            return out + struct.pack("<I", 8) + s(value)
        if isinstance(value, list):
            return out + struct.pack("<IIQ", 9, 8, len(value)) + b"".join(s(v) for v in value)
        raise TypeError(value)

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(kv(k, v) for k, v in meta.items())
    offset, infos, blobs = 0, b"", b""
    for name, shape, type_id, data in tensors:
        infos += s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        infos += struct.pack("<IQ", type_id, offset)
        pad = (-len(data)) % align
        blobs += data + b"\0" * pad
        offset += len(data) + pad
    pre = head + infos
    pad = (-len(pre)) % align
    with open(path, "wb") as f:
        f.write(pre + b"\0" * pad + blobs)


# ------------------------------------------------------------------------------------------ safetensors
def test_safetensors_roundtrip_and_validation(tmp_path):
    tensors = {"w": torch.randn(3, 4), "i": torch.arange(5), "h": torch.randn(2, 2).bfloat16(),
               "leer": torch.zeros(0, 3), "skalar": torch.tensor(2.5)}
    path = tmp_path / "m.safetensors"
    sha = save_safetensors(tensors, path, {"format": "pt"})
    assert len(sha) == 64
    header = read_safetensors_header(path)
    assert header.parameters == 12 + 5 + 4 + 0 + 1 and header.metadata == {"format": "pt"}
    back = load_safetensors(path)
    for k, v in tensors.items():
        assert back[k].dtype == v.dtype and torch.equal(back[k], v), k
    assert set(load_safetensors(path, names=["w"])) == {"w"}

    data = path.read_bytes()
    (tmp_path / "kurz.safetensors").write_bytes(data[:-3])
    with pytest.raises(TensorFileError, match="abgeschnitten"):
        read_safetensors_header(tmp_path / "kurz.safetensors")
    (tmp_path / "lang.safetensors").write_bytes(data + b"xx")
    with pytest.raises(TensorFileError, match="überzähligen"):
        read_safetensors_header(tmp_path / "lang.safetensors")
    (tmp_path / "müll.safetensors").write_bytes(b"\xff" * 64)
    with pytest.raises(TensorFileError):
        read_safetensors_header(tmp_path / "müll.safetensors")
    (tmp_path / "winzig.safetensors").write_bytes(b"abc")
    with pytest.raises(TensorFileError, match="zu klein"):
        read_safetensors_header(tmp_path / "winzig.safetensors")


def test_safetensors_header_lies_about_sizes(tmp_path):
    """Ein Kopf, dessen Offsets nicht zur Form passen, wird abgelehnt – bevor irgendetwas gelesen wird."""
    hdr = json.dumps({"x": {"dtype": "F32", "shape": [10], "data_offsets": [0, 8]}}).encode()
    hdr += b" " * (-len(hdr) % 8)
    (tmp_path / "lüge.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 8)
    with pytest.raises(TensorFileError, match="passen nicht"):
        read_safetensors_header(tmp_path / "lüge.safetensors")
    hdr = json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                      "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}).encode()
    (tmp_path / "überlappung.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 12)
    with pytest.raises(TensorFileError, match="Lücke oder Überlappung"):
        read_safetensors_header(tmp_path / "überlappung.safetensors")


def test_safetensors_saving_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "a.safetensors"
    save_safetensors({"x": torch.ones(2)}, path)
    before = path.read_bytes()
    from ki_baukasten.core import tensorfile

    monkeypatch.setattr(tensorfile, "_tensor_bytes", lambda t: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        save_safetensors({"x": torch.zeros(2)}, path)
    assert path.read_bytes() == before                          # alte Datei unversehrt
    assert not [f for f in tmp_path.iterdir() if f.name.startswith(".")]


# ------------------------------------------------------------------------------------------ GGUF
def test_gguf_header_and_completeness(tmp_path):
    n = 64
    meta = {"general.architecture": "llama", "llama.context_length": 4096, "llama.embedding_length": 8,
            "llama.block_count": 2, "llama.attention.head_count": 2, "llama.attention.head_count_kv": 1,
            "tokenizer.ggml.tokens": [f"t{i}" for i in range(100)]}
    q8_bytes = (n // 32) * GGML_TYPES[8][2]
    path = tmp_path / "klein-q8.gguf"
    write_gguf(path, meta, [("blk.0.attn.weight", (8, 8), 8, b"\1" * q8_bytes),
                            ("norm.weight", (8,), 0, b"\0" * 32)])
    info = read_gguf(path)
    assert info.version == 3 and info.parameters == 72 and not info.problems
    m = inspect_model(path)
    assert m.kind == "gguf" and m.architecture == "llama" and m.context == 4096 and m.layers == 2
    assert m.kv_heads == 1 and m.vocab == 100 and m.has_tokenizer and m.quantization == "Q8_0" and m.complete
    assert m.kv_bytes_per_token(2.0) == 2 * 2 * 1 * 4 * 2          # 2·Schichten·kv_heads·head_dim(8/2)·Bytes

    path.write_bytes(path.read_bytes()[:-40])                      # abgeschnitten
    broken = inspect_model(path)
    assert not broken.complete and any("abgeschnitten" in p for p in broken.problems)
    bad = tmp_path / "x.gguf"
    bad.write_bytes(b"NOPE" + b"\0" * 64)
    assert not inspect_model(bad).complete


def test_gguf_rejects_absurd_headers(tmp_path):
    path = tmp_path / "boese.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 10 ** 12, 0))
    with pytest.raises(TensorFileError, match="unplausible"):
        read_gguf(path)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 40))
    with pytest.raises(TensorFileError):
        read_gguf(path)


# ------------------------------------------------------------------------------------------ Katalog
def _hf_folder(root, name="llm", with_second_shard=True, tokenizer=True):
    d = root / name
    d.mkdir()
    save_safetensors({"w": torch.randn(8, 8), "b": torch.randn(8)}, d / "model-00001-of-00002.safetensors")
    weight_map = {"w": "model-00001-of-00002.safetensors", "b": "model-00001-of-00002.safetensors",
                  "w2": "model-00002-of-00002.safetensors"}
    if with_second_shard:
        save_safetensors({"w2": torch.randn(8, 8).half()}, d / "model-00002-of-00002.safetensors")
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 100}, "weight_map": weight_map}))
    (d / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 2, "hidden_size": 8, "num_attention_heads": 2,
        "num_key_value_heads": 1, "max_position_embeddings": 128, "vocab_size": 100}))
    if tokenizer:
        (d / "tokenizer.json").write_text("{}")
    return d


def test_catalog_detects_complete_and_incomplete_models(tmp_path):
    good = _hf_folder(tmp_path, "gut")
    m = inspect_model(good)
    assert m.complete and m.kind == "huggingface" and m.shards == 2 and m.parameters == 64 + 8 + 64
    assert m.architecture == "LlamaForCausalLM" and m.layers == 2 and m.kv_heads == 1 and m.has_tokenizer
    assert set(m.dtypes) == {"F32", "F16"}

    broken = _hf_folder(tmp_path, "kaputt", with_second_shard=False, tokenizer=False)
    mb = inspect_model(broken)
    assert not mb.complete and any("Teile fehlen" in p for p in mb.problems)
    assert any("Tokenizer" in w for w in mb.warnings)

    found = {x.name: x for x in scan_models(tmp_path)}
    assert set(found) == {"gut", "kaputt"} and found["gut"].complete and not found["kaputt"].complete


def test_catalog_flags_pickles_and_remote_code(tmp_path):
    torch.save({"w": torch.zeros(2)}, tmp_path / "alt.pt")
    m = inspect_model(tmp_path / "alt.pt")
    assert m.kind == "pytorch" and any("Pickle" in w for w in m.warnings)
    d = tmp_path / "code"
    d.mkdir()
    save_safetensors({"w": torch.zeros(2)}, d / "model.safetensors")
    (d / "config.json").write_text(json.dumps({"auto_map": {"AutoModel": "x.Y"}, "model_type": "x"}))
    assert inspect_model(d).needs_code
    assert not inspect_model(tmp_path / "gibt-es-nicht").complete


def test_catalog_checksums(tmp_path):
    import hashlib

    path = tmp_path / "a.safetensors"
    save_safetensors({"w": torch.ones(4)}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "a.safetensors.sha256").write_text(f"{digest}  a.safetensors\n")
    assert inspect_model(path, verify=True).verified is True
    (tmp_path / "a.safetensors.sha256").write_text(f"{'0' * 64}  a.safetensors\n")
    bad = inspect_model(path, verify=True)
    assert bad.verified is False and not bad.complete
    (tmp_path / "a.safetensors.sha256").unlink()
    assert inspect_model(path, verify=True).verified is None


def test_catalog_cli(tmp_path, capsys):
    _hf_folder(tmp_path, "gut")
    with pytest.raises(SystemExit) as e:
        cli(["katalog", str(tmp_path)])
    assert e.value.code == 0 and "gut" in capsys.readouterr().out
    _hf_folder(tmp_path, "kaputt", with_second_shard=False)
    with pytest.raises(SystemExit) as e:
        cli(["katalog", str(tmp_path), "--json"])
    assert e.value.code == 1
    data = json.loads(capsys.readouterr().out)
    assert {d["name"] for d in data} == {"gut", "kaputt"}


def test_external_model_preflight_and_own_safetensors_reader(tmp_path):
    from ki_baukasten.core import ConfigError
    from ki_baukasten.models.external import ExternalModel, ExternalModelConfig

    p = kb.Project.from_preset("sprachmodell_mini")
    model = p.build()
    arch = p.config.model                                    # enthält die beim Bauen angepasste Vokabulargröße
    path = tmp_path / "w.safetensors"
    save_safetensors(model.state_dict(), path)
    ext = ExternalModel(ExternalModelConfig(path=str(path), format="safetensors", architecture=arch))
    assert ext.import_report["katalog"]["vollstaendig"] and ext.import_report["loaded"] == len(model.state_dict())
    path.write_bytes(path.read_bytes()[:-100])
    with pytest.raises(ConfigError, match="unvollständig"):
        ExternalModel(ExternalModelConfig(path=str(path), format="safetensors", architecture=arch))


# ------------------------------------------------------------------------------------------ Hardware / Ressourcen
def test_hardware_profile_has_cores_ram_disk():
    hw = detect("cpu")
    assert hw.threads >= 1 and hw.physical_cores and hw.physical_cores <= hw.cpu_cores
    assert hw.ram_available_gb and 0 < hw.ram_available_gb <= hw.ram_gb + 0.01
    assert hw.disk_free_gb and hw.disk_free_gb > 0
    d = hw.to_dict()
    assert d["threads"] == hw.threads and isinstance(d["cpu_flags"], list)
    assert "Kerne" in report_text(hw, {})


def test_weights_bytes_matches_real_quantization():
    model = kb.Project.from_preset("sprachmodell_mini").build()
    full = weights_bytes(model)
    assert full == sum(p.numel() * p.element_size() for p in model.parameters()) + sum(
        b.numel() * b.element_size() for b in model.buffers())
    pred8, pred4 = weights_bytes(model, "int8"), weights_bytes(model, "int4")
    assert pred4 < pred8 < full
    from ki_baukasten.memory.quant import quantize_model

    quantize_model(model, "int8", 128, "lm_head", None, None)
    assert abs(weights_bytes(model) - pred8) / pred8 < 0.02          # Vorhersage ≈ echte Quantisierung
    assert weights_bytes(kb.Project.from_preset("sprachmodell_mini").build(), dtype="bf16") < full


def test_kv_profile_is_measured_and_scales_with_dtype():
    from ki_baukasten.components.cache import KVCacheConfig

    model = kb.Project.from_preset("sprachmodell_mini").build()
    prof = kv_profile(model)
    assert prof.supported and prof.per_token > 0 and prof.constant == 0
    cache = model.new_cache()                                   # unabhängige Messung bei einer dritten Länge
    with torch.no_grad():
        model(torch.randint(0, 40, (1, 20)), cache=cache)
    assert prof.per_token == pytest.approx(cache.nbytes() / cache.seen, rel=0.01)
    int8 = kv_profile(model, KVCacheConfig(dtype="int8"))
    assert int8.per_token < prof.per_token / 3
    win = kv_profile(model, KVCacheConfig(max_length=16))
    assert win.window == 16 and win.bytes_for(1000) == win.bytes_for(16)


def test_resource_plan_limits_and_variants():
    model = kb.Project.from_preset("sprachmodell_mini").build()
    big = plan_inference(model, budget_gb=1.0)
    assert big.max_context(1) == model.config.max_seq_len and big.fits(64, 4) and big.max_batch(64) > 10
    tiny = plan_inference(model, budget_gb=0.004)            # 4 MB: Gewichte (3 MB) + Reserve passen kaum
    assert tiny.max_context(1) < model.config.max_seq_len
    assert tiny.total(64, 1) > big.weights_bytes
    assert [v["name"] for v in big.variants] == ["aktuell", "int8", "int4"]
    assert big.variants[2]["weights_bytes"] < big.variants[1]["weights_bytes"] < big.variants[0]["weights_bytes"]
    none = plan_inference(model, budget_gb=0.0001)
    assert none.max_context(1) == 0 and none.notes
    assert "Ressourcenplan" in str(big) and big.to_dict()["variants"]


def test_resource_plan_from_catalog_needs_no_model(tmp_path):
    folder = _hf_folder(tmp_path)
    m = inspect_model(folder)
    plan = plan_from_catalog(m, budget_gb=1.0)
    assert plan.cache.per_token == m.kv_bytes_per_token(2.0) and plan.weights_bytes == m.size_bytes


def test_resource_plan_cli(capsys):
    cli(["ressourcen", "sprachmodell_mini", "--budget", "1", "--json"])
    out = capsys.readouterr().out
    data = json.loads(out[out.index("{"):])
    assert data["max_context_batch1"] == 128 and data["variants"][0]["name"] == "aktuell"


# ------------------------------------------------------------------------------------------ Kompatibilität
RTX2060 = HardwareInfo("cuda", "GeForce RTX 2060", (7, 5), bf16=False, memory_gb=6, cpu_cores=8, physical_cores=4,
                       disk_free_gb=100)


def test_compat_flags_bf16_on_turing_and_applies_fix():
    p = kb.Project.from_preset("sprachmodell_mini")
    p.set("memory.mixed_precision", "bf16")
    issues = check_compat(p.config, RTX2060)
    bf = [i for i in issues if i.id == "bf16-gpu"]
    assert bf and bf[0].severity == "warnung" and "7.5" in bf[0].message
    assert apply_fixes(p, issues)
    assert p.config.memory.mixed_precision == "fp16"
    assert not [i for i in check_compat(p.config, RTX2060) if i.id == "bf16-gpu"]


def test_compat_rules_for_inconsistent_settings():
    p = kb.Project.from_preset("sprachmodell_mini")
    p.set("memory.cpu_threads", 64)
    p.set("memory.cudnn_benchmark", True)
    p.set("memory.compile", True)
    p.set("memory.offload.mode", "stream")
    cpu = detect("cpu")
    ids = {i.id for i in check_compat(p.config, cpu)}
    assert {"threads-viel", "nur-gpu", "compile-offload", "offload-cpu"} <= ids
    p.set("memory.mixed_precision", "fp16")
    assert "fp16-cpu" in {i.id for i in check_compat(p.config, cpu)}
    assert "Kompatibilität" in format_issues(check_compat(p.config, cpu))
    clean = kb.Project.from_preset("sprachmodell_mini")
    assert not [i for i in check_compat(clean.config, cpu) if i.severity != "hinweis"]


def test_compat_offline_rules(tmp_path):
    p = kb.Project.from_preset("tabellen_klassifikation")
    p.set("model", {"name": "extern", "path": "gpt2", "format": "huggingface"})
    hub = [i for i in check_compat(p.config, detect("cpu")) if i.id == "hf-offline"]
    assert hub and hub[0].severity == "fehler" and "Netz" in hub[0].message
    p.set("model.path", str(tmp_path))                         # lokaler Ordner → in Ordnung
    assert not [i for i in check_compat(p.config, detect("cpu")) if i.id == "hf-offline"]
    p.set("runtime.network_guard", "lokal")
    p.set("training.distributed.strategy", "ddp")
    assert "guard-verteilt" in {i.id for i in check_compat(p.config, detect("cpu"))}


def test_project_compat_method_and_cli(capsys):
    p = kb.Project.from_preset("sprachmodell_mini")
    p.set("memory.cpu_threads", 64)
    assert any(i.id == "threads-viel" for i in p.compat())
    p.compat(apply=True)
    assert p.config.memory.cpu_threads <= detect("cpu").cpu_cores
    with pytest.raises(SystemExit) as e:
        cli(["kompatibel", "sprachmodell_mini", "--setze", "memory.cpu_threads=64"])
    assert e.value.code == 0 and "cpu_threads" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------ Präzision
def test_recipes_respect_hardware_and_strictness():
    p = kb.Project.from_preset("sprachmodell_mini")
    with pytest.warns(UserWarning, match="weiche|Weiche"):
        apply_recipe(p, "bf16_gemischt", hardware=RTX2060)
    assert p.config.memory.mixed_precision == "auto"                    # Ausweich-Rezept 'ausgewogen'
    with pytest.raises(kb.core.ConfigError, match="strict_precision"):
        apply_recipe(p, "bf16_gemischt", strict=True, hardware=RTX2060)
    assert recommend_recipe(RTX2060) == "fp16_gemischt"
    assert recommend_recipe(HardwareInfo("cuda", "A100", (8, 0), bf16=True)) == "bf16_gemischt"
    assert apply_recipe(p, "fp16_gemischt", hardware=RTX2060) and p.config.memory.mixed_precision == "fp16"
    assert set(RECIPES) >= {"genau", "ausgewogen", "bf16_gemischt", "fp16_gemischt", "bf16_rein", "tf32", "sparsam_4bit"}


def test_strict_precision_blocks_emulated_bf16_in_resolver():
    from ki_baukasten.core import ConfigError
    from ki_baukasten.memory.hardware import resolve

    cfg = kb.Project.from_preset("sprachmodell_mini").config.memory
    cfg = cfg.replace(mixed_precision="fp16", strict_precision=True)
    with pytest.raises(ConfigError, match="nicht sinnvoll"):
        resolve(cfg, torch.device("cpu"))
    assert resolve(cfg.replace(strict_precision=False), torch.device("cpu"))["mixed_precision"][0] == "fp16"


def test_pure_bf16_keeps_norms_in_float32_and_trains():
    p = kb.Project.from_preset("sprachmodell_mini")
    p.set("memory.param_dtype", "bfloat16")
    model = p.build()
    mm = MemoryManager(p.config.memory)
    model = mm.prepare_model(model)
    kinds = {n: q.dtype for n, q in model.named_parameters()}
    norms = [n for n in kinds if "norm" in n]
    assert norms and all(kinds[n] == torch.float32 for n in norms)
    assert any(d == torch.bfloat16 for d in kinds.values())
    out = model(model.example_input(2))
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()
    out.float().logsumexp(-1).mean().backward()
    assert all(q.grad is not None for q in model.parameters() if q.requires_grad)
    # keep_fp32 = none lässt alles in bf16
    p2 = kb.Project.from_preset("sprachmodell_mini")
    p2.set("memory.param_dtype", "bfloat16")
    p2.set("memory.keep_fp32", "none")
    m2 = MemoryManager(p2.config.memory).prepare_model(p2.build())
    assert {q.dtype for q in m2.parameters()} == {torch.bfloat16}


def test_fp32_islands_is_idempotent():
    model = kb.Project.from_preset("sprachmodell_mini").build().to(torch.bfloat16)
    first = fp32_islands(model, torch.bfloat16, "auto")
    assert first > 0 and fp32_islands(model, torch.bfloat16, "auto") == 0
    assert fp32_islands(model, torch.float32, "auto") == 0


def test_engaged_report_reflects_reality():
    p = kb.Project.from_preset("sprachmodell_mini")
    p.set("training.epochs", 1)
    p.set("training.verbose", False)
    p.train()
    text = p.engaged_report()
    assert "Rechenpräzision" in text and "✗" not in text
    model = p.model
    p.set("memory.quantization", "int8")                             # Einstellung geändert, Modell noch unverändert
    rows = {r["name"]: r for r in engaged_report(MemoryManager(p.config.memory), model)}
    assert rows["Quantisierte Schichten"]["ok"] is False             # konfiguriert, aber nicht angewendet


# ------------------------------------------------------------------------------------------ Platz / Doctor
def test_disk_preflight(tmp_path):
    atomic_save({"w": torch.zeros(10)}, tmp_path / "ok.pt")
    with pytest.raises(OSError, match="Zu wenig Speicherplatz"):
        ensure_space(tmp_path / "x.pt", 10 ** 18)
    assert estimate_bytes({"a": torch.zeros(1000), "b": [torch.zeros(10)]}) >= 4040
    shared = torch.zeros(1000)
    assert estimate_bytes({"a": shared, "b": shared}) < 2 * 4000          # geteilter Speicher zählt einmal


def test_doctor_runs_and_reports(tmp_path, capsys):
    findings = run_doctor(tmp_path, selftest=False, models_dir=str(tmp_path / "modelle"))
    text = format_findings(findings)
    assert "PyTorch" in text and "Registries" in text and exit_code(findings) == 0
    (tmp_path / "modelle").mkdir()
    _hf_folder(tmp_path / "modelle", "kaputt", with_second_shard=False)
    again = run_doctor(tmp_path, selftest=False, models_dir=str(tmp_path / "modelle"))
    assert any(f.group == "Modelle" and f.status == "warnung" for f in again)
    with pytest.raises(SystemExit) as e:
        cli(["doctor", str(tmp_path), "--ohne-selbsttest", "--modelle", str(tmp_path / "modelle")])
    assert e.value.code == 0 and "Ergebnis" in capsys.readouterr().out


def test_doctor_selftest_runs_offline(tmp_path):
    findings = run_doctor(tmp_path, selftest=True, models_dir=str(tmp_path / "x"))
    st = [f for f in findings if f.group == "Selbsttest"]
    assert st and st[0].status == "ok", st
