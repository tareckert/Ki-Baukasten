"""
ki_baukasten.core.catalog
=========================

**Lokaler Modellkatalog** – Modelle auf der eigenen Platte finden, prüfen und beschreiben, *ohne sie zu laden*
und ohne Konto oder Modell-Hub.

Für jede Datei bzw. jeden Ordner wird gelesen, was im Kopf steht: Format, Parameterzahl, Datentypen/Quantisierung,
Architektur, Kontextlänge, Anzahl Schichten/Köpfe – und ob alles vollständig ist (abgeschnittene Datei, fehlende
Teile eines geteilten Modells, fehlender Tokenizer).

======================  ======================================================================================
Format                  Prüfung
======================  ======================================================================================
``.safetensors``        Kopf, lückenlose Offsets, Dateilänge; geteilt: Index ↔ vorhandene Teile ↔ Tensoren
``.gguf``               Metadaten, Tensor-Verzeichnis, Quantisierung, Dateilänge
``.pt`` ``.pth`` ``.bin``  Größe; **Warnung** (Pickle kann beim Laden Code ausführen)
``.pt2`` / TorchScript  Größe
Hugging-Face-Ordner     ``config.json`` + Gewichte + Tokenizer; Hinweis bei eigenem Python-Code (``auto_map``)
Baukasten-Projekt       ``projekt.json`` (+ Checkpoints)
======================  ======================================================================================

Das Modul braucht kein PyTorch (``python -m ki_baukasten katalog``).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .safeio import sha256_file
from .tensorfile import (
    ST_DTYPES, TensorFileError, read_gguf, read_safetensors_header,
)

_WEIGHT_EXT = {".safetensors", ".gguf", ".pt", ".pth", ".bin", ".pt2", ".ts", ".ckpt"}
_PICKLE_EXT = {".pt", ".pth", ".bin", ".ckpt"}
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "vocab.json", "vocab.txt", "merges.txt", "spiece.model",
                    "tokenizer_config.json")


@dataclass
class LocalModel:
    path: str
    name: str
    kind: str                                   # safetensors | safetensors-geteilt | gguf | pytorch | export | huggingface | projekt
    size_bytes: int = 0
    parameters: int | None = None
    dtypes: dict[str, int] = field(default_factory=dict)      # Datentyp → Parameterzahl
    quantization: str | None = None
    architecture: str | None = None
    layers: int | None = None
    hidden: int | None = None
    heads: int | None = None
    kv_heads: int | None = None
    head_dim: int | None = None
    context: int | None = None
    vocab: int | None = None
    shards: int = 1
    has_tokenizer: bool | None = None
    needs_code: bool = False                    # Ordner bringt eigenen Python-Code mit (trust_remote_code nötig)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sha256: str | None = None
    verified: bool | None = None                # Prüfsumme gegen .sha256/SHA256SUMS: True/False/None (keine Vorgabe)
    files: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.problems

    @property
    def dominant_dtype(self) -> str | None:
        return max(self.dtypes, key=self.dtypes.get) if self.dtypes else None

    def kv_bytes_per_token(self, dtype_bytes: float = 2.0) -> float | None:
        """Bytes des KV-Caches je Token und Sequenz – analytisch aus der Konfiguration (ohne das Modell zu laden)."""
        if not (self.layers and (self.kv_heads or self.heads) and (self.head_dim or (self.hidden and self.heads))):
            return None
        hd = self.head_dim or self.hidden // self.heads
        return 2.0 * self.layers * (self.kv_heads or self.heads) * hd * dtype_bytes

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["complete"] = self.complete
        return d

    def line(self) -> str:
        n = f"{self.parameters / 1e9:.2f} Mrd." if (self.parameters or 0) >= 1e9 else (
            f"{(self.parameters or 0) / 1e6:.1f} Mio." if self.parameters else "?")
        ok = "✓" if self.complete else "✗"
        q = f" · {self.quantization}" if self.quantization else (f" · {self.dominant_dtype}" if self.dominant_dtype else "")
        ctx = f" · Kontext {self.context}" if self.context else ""
        arch = f" · {self.architecture}" if self.architecture else ""
        return f"{ok} {self.name:<32} {self.kind:<20} {n:>10}{q}{arch}{ctx} · {self.size_bytes / 2**30:.2f} GB"


# ---------------------------------------------------------------------------------------------- Hilfen
def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _apply_config(m: LocalModel, cfg: dict[str, Any]) -> None:
    """Architektur-Eckdaten aus einer Hugging-Face-``config.json``."""
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    get = lambda *keys: next((text[k] for k in keys if isinstance(text.get(k), int)), None)    # noqa: E731
    archs = cfg.get("architectures")
    m.architecture = m.architecture or (archs[0] if isinstance(archs, list) and archs else cfg.get("model_type"))
    m.layers = m.layers or get("num_hidden_layers", "n_layer", "num_layers", "n_layers")
    m.hidden = m.hidden or get("hidden_size", "n_embd", "d_model", "dim")
    m.heads = m.heads or get("num_attention_heads", "n_head", "num_heads", "n_heads")
    m.kv_heads = m.kv_heads or get("num_key_value_heads", "n_head_kv", "num_kv_heads")
    m.head_dim = m.head_dim or get("head_dim")
    m.context = m.context or get("max_position_embeddings", "n_positions", "n_ctx", "max_seq_len", "seq_length")
    m.vocab = m.vocab or get("vocab_size")
    if "auto_map" in cfg:
        m.needs_code = True
        m.warnings.append("Der Ordner bringt eigenen Python-Code mit (auto_map) – wird nur mit "
                          "runtime.trust_remote_code ausgeführt.")


def _expected_sums(path: Path) -> dict[str, str]:
    """Erwartete Prüfsummen aus ``<datei>.sha256`` bzw. ``SHA256SUMS`` im selben Ordner."""
    out: dict[str, str] = {}
    folder = path if path.is_dir() else path.parent
    sources = [folder / "SHA256SUMS", folder / "sha256sums.txt"]
    if path.is_file():
        sources.append(path.with_name(path.name + ".sha256"))
    for src in sources:
        try:
            for line in src.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line.strip())
                if m:
                    out[Path(m.group(2)).name] = m.group(1).lower()
                elif src.suffix == ".sha256" and re.fullmatch(r"[0-9a-fA-F]{64}", line.strip()):
                    out[path.name] = line.strip().lower()
        except OSError:
            continue
    return out


def _verify(m: LocalModel, files: list[Path]) -> None:
    sums = {}
    for f in files:
        sums.update(_expected_sums(f))
    todo = [f for f in files if f.name in sums]
    if not todo:
        m.verified = None
        m.warnings.append("Keine Prüfsummen-Vorgabe (.sha256/SHA256SUMS) gefunden – Integrität nicht belegbar.")
        return
    bad = []
    for f in todo:
        if sha256_file(f) != sums[f.name]:
            bad.append(f.name)
    m.verified = not bad
    if bad:
        m.problems.append("Prüfsumme stimmt nicht: " + ", ".join(bad))
    if len(files) == 1:
        m.sha256 = sums.get(files[0].name)


# ---------------------------------------------------------------------------------------------- Einzeldateien
def _inspect_safetensors(m: LocalModel, files: list[Path], index: dict[str, Any] | None) -> None:
    total = 0
    seen: dict[str, str] = {}
    for f in files:
        try:
            h = read_safetensors_header(f)
        except TensorFileError as exc:
            m.problems.append(str(exc))
            continue
        total += h.parameters
        for dt, n in h.dtype_counts().items():
            m.dtypes[dt] = m.dtypes.get(dt, 0) + n
        for name in h.tensors:
            if name in seen:
                m.warnings.append(f"Tensor '{name}' steht in zwei Teilen ({seen[name]} und {f.name}).")
            seen[name] = f.name
    if total:
        m.parameters = total
    if index is not None:
        weight_map = index.get("weight_map", {})
        for tensor, shard in weight_map.items():
            if shard in {f.name for f in files} and tensor not in seen:
                m.problems.append(f"Tensor '{tensor}' fehlt in {shard}.")
        missing = sorted({s for s in weight_map.values()} - {f.name for f in files})
        if missing:
            m.problems.append("Teile fehlen: " + ", ".join(missing))
        expected = (index.get("metadata") or {}).get("total_size")
        if isinstance(expected, int):
            actual = sum(f.stat().st_size for f in files)
            if actual < expected:
                m.problems.append(f"Gewichte kleiner als im Index vermerkt ({actual} < {expected} Bytes).")
    m.quantization = _st_quantization(m)


def _st_quantization(m: LocalModel) -> str | None:
    names = {k: v for k, v in m.dtypes.items()}
    if not names:
        return None
    dom = m.dominant_dtype
    if dom in ("I8", "U8") and m.parameters:
        return "8/4-Bit-gepackt (int8/uint8)"
    return {"F32": "fp32", "F16": "fp16", "BF16": "bf16", "F64": "fp64"}.get(dom or "", dom)


def _inspect_gguf(m: LocalModel, f: Path) -> None:
    try:
        info = read_gguf(f)
    except TensorFileError as exc:
        m.problems.append(str(exc))
        return
    m.problems += info.problems
    m.warnings += info.warnings
    md = info.metadata
    arch = md.get("general.architecture")
    m.architecture = str(arch) if arch else None
    m.parameters = info.parameters
    counts = info.type_counts()
    m.dtypes = counts
    # Quantisierung: häufigster Typ unter den 2D-Gewichten
    weights: dict[str, int] = {}
    for t in info.tensors:
        if len(t.shape) >= 2:
            weights[t.type_name] = weights.get(t.type_name, 0) + t.numel
    m.quantization = max(weights, key=weights.get) if weights else None

    def g(suffix: str) -> Any:
        return md.get(f"{arch}.{suffix}") if arch else None

    def as_int(v: Any) -> int | None:
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    m.context = as_int(g("context_length"))
    m.hidden = as_int(g("embedding_length"))
    m.layers = as_int(g("block_count"))
    m.heads = as_int(g("attention.head_count"))
    m.kv_heads = as_int(g("attention.head_count_kv")) or m.heads
    toks = md.get("tokenizer.ggml.tokens")
    m.vocab = toks["__array__"] if isinstance(toks, dict) else (len(toks) if isinstance(toks, list) else as_int(g("vocab_size")))
    m.has_tokenizer = toks is not None
    if not m.has_tokenizer:
        m.warnings.append("Kein Tokenizer in der GGUF-Datei.")


# ---------------------------------------------------------------------------------------------- Einstieg
def inspect_model(path: str | Path, verify: bool = False) -> LocalModel:
    """Beschreibt und prüft ein Modell (Datei oder Ordner). ``verify`` vergleicht Prüfsummen, wenn welche vorliegen."""
    p = Path(path).expanduser()
    if not p.exists():
        m = LocalModel(str(p), p.name, "fehlt")
        m.problems.append(f"'{p}' existiert nicht.")
        return m
    if p.is_file():
        return _inspect_file(p, verify)
    return _inspect_dir(p, verify)


def _inspect_file(p: Path, verify: bool) -> LocalModel:
    ext = p.suffix.lower()
    m = LocalModel(str(p), p.name, "unbekannt", size_bytes=p.stat().st_size, files=[p.name])
    if m.size_bytes == 0:
        m.problems.append("Datei ist leer.")
    if ext == ".safetensors":
        m.kind = "safetensors"
        _inspect_safetensors(m, [p], None)
        cfg = _read_json(p.with_name("config.json"))
        if cfg:
            _apply_config(m, cfg)
    elif ext == ".gguf":
        m.kind = "gguf"
        _inspect_gguf(m, p)
    elif ext in _PICKLE_EXT:
        m.kind = "pytorch"
        m.warnings.append("Pickle-Format: beim Laden kann Code ausgeführt werden. Der Baukasten lädt es standardmäßig "
                          "nur als reine Tensoren (weights_only); sicherer ist .safetensors.")
    elif ext in (".pt2", ".ts"):
        m.kind = "export" if ext == ".pt2" else "torchscript"
    else:
        m.problems.append(f"Dateiendung '{ext}' ist kein bekanntes Modellformat.")
    if verify:
        _verify(m, [p])
    return m


def _inspect_dir(p: Path, verify: bool) -> LocalModel:
    names = {f.name for f in p.iterdir() if f.is_file()}
    total = sum(f.stat().st_size for f in p.iterdir() if f.is_file())
    m = LocalModel(str(p), p.name, "unbekannt", size_bytes=total)
    if "projekt.json" in names:
        m.kind = "projekt"
        m.files = sorted(names)
        data = _read_json(p / "projekt.json") or {}
        m.architecture = (data.get("model") or {}).get("type") if isinstance(data.get("model"), dict) else None
        return m
    cfg = _read_json(p / "config.json")
    shards_st = sorted(f for f in p.glob("*.safetensors"))
    index_st = _read_json(p / "model.safetensors.index.json")
    ggufs = sorted(p.glob("*.gguf"))
    bins = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in (".bin", ".pt", ".pth")
                  and f.name.startswith(("pytorch_model", "model")))
    files: list[Path] = []
    if shards_st or index_st is not None:
        m.kind = "huggingface" if cfg else ("safetensors-geteilt" if index_st is not None else "safetensors")
        files = shards_st
        m.shards = len(shards_st)
        if index_st is not None and not shards_st:
            m.problems.append("Index vorhanden, aber keine .safetensors-Teile im Ordner.")
        _inspect_safetensors(m, shards_st, index_st)
    elif ggufs:
        m.kind = "gguf"
        files = ggufs
        m.shards = len(ggufs)
        _inspect_gguf(m, ggufs[0])
        if len(ggufs) > 1:
            m.warnings.append(f"{len(ggufs)} GGUF-Dateien im Ordner – geprüft wurde {ggufs[0].name}.")
    elif bins:
        m.kind = "huggingface" if cfg else "pytorch"
        files = bins
        m.shards = len(bins)
        idx = _read_json(p / "pytorch_model.bin.index.json")
        if idx:
            missing = sorted(set(idx.get("weight_map", {}).values()) - {f.name for f in bins})
            if missing:
                m.problems.append("Teile fehlen: " + ", ".join(missing))
        m.warnings.append("Pickle-Format (.bin): beim Laden kann Code ausgeführt werden – safetensors bevorzugen.")
    elif (p / "model.pt2").exists():
        m.kind = "export"
    else:
        m.problems.append("Keine Gewichte gefunden (.safetensors, .gguf, .bin, .pt …).")
    if cfg:
        _apply_config(m, cfg)
        m.kind = "huggingface" if m.kind in ("safetensors", "pytorch", "unbekannt") else m.kind
        if m.kind == "huggingface" and ggufs:
            m.kind = "gguf"
    present = [t for t in _TOKENIZER_FILES if t in names]
    if m.has_tokenizer is None:
        m.has_tokenizer = bool(present)
    if m.kind in ("huggingface", "safetensors-geteilt") and not present:
        m.warnings.append("Kein Tokenizer im Ordner (tokenizer.json / tokenizer.model / vocab.json).")
    if cfg is None and m.kind in ("huggingface",):
        m.warnings.append("Keine config.json.")
    m.files = sorted(f.name for f in files) or sorted(names)
    if verify and files:
        _verify(m, files)
    return m


def scan_models(root: str | Path, depth: int = 3, verify: bool = False) -> list[LocalModel]:
    """Findet Modelle unter ``root`` (Dateien und Ordner bis ``depth`` Ebenen tief)."""
    root = Path(root).expanduser()
    out: list[LocalModel] = []
    if not root.exists():
        return out

    def is_model_dir(d: Path) -> bool:
        try:
            names = {f.name for f in d.iterdir() if f.is_file()}
        except OSError:
            return False
        return bool(names & {"config.json", "projekt.json", "model.safetensors.index.json"}) or any(
            n.endswith((".safetensors", ".gguf")) for n in names)

    def walk(d: Path, level: int) -> None:
        if is_model_dir(d):
            names = [f for f in d.iterdir() if f.is_file()]
            # Ordner mit mehreren unabhängigen Einzeldateien: jede Datei einzeln listen
            weights = [f for f in names if f.suffix.lower() in (".safetensors", ".gguf")]
            indexed = (d / "model.safetensors.index.json").exists() or (d / "config.json").exists() \
                or (d / "projekt.json").exists()
            if len(weights) > 1 and not indexed and all(w.suffix == ".gguf" for w in weights):
                out.extend(inspect_model(w, verify) for w in weights)
            else:
                out.append(inspect_model(d, verify))
            return
        try:
            entries = sorted(d.iterdir())
        except OSError:
            return
        for e in entries:
            if e.is_file() and e.suffix.lower() in _WEIGHT_EXT:
                out.append(inspect_model(e, verify))
            elif e.is_dir() and level < depth and not e.name.startswith("."):
                walk(e, level + 1)

    if root.is_file():
        return [inspect_model(root, verify)]
    walk(root, 0)
    return out


def format_catalog(models: list[LocalModel]) -> str:
    if not models:
        return "Keine Modelle gefunden."
    lines = [f"{len(models)} Modell(e):"]
    for m in models:
        lines.append("  " + m.line())
        for w in m.problems:
            lines.append(f"      ✗ {w}")
        for w in m.warnings:
            lines.append(f"      ! {w}")
    return "\n".join(lines)


__all__ = ["LocalModel", "inspect_model", "scan_models", "format_catalog", "ST_DTYPES"]
