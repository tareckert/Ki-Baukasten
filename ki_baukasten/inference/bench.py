"""
ki_baukasten.inference.bench
============================

**Inferenz messen**: Zeit bis zum ersten Token (Prefill), Tokens pro Sekunde beim Erzeugen, Cache-Größe – für
verschiedene Varianten (ohne/mit Cache, Prompt-Lookup, Entwurfsmodell) im Vergleich. Gemessen wird mit echten Läufen auf
dem aktuellen Gerät, nach einem Aufwärmlauf; angegeben ist der Median.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from ..models.transformer import GenerationConfig


@dataclass
class BenchResult:
    name: str
    prompt_len: int
    new_tokens: int
    batch: int
    ttft_s: float
    decode_tokens_per_s: float
    total_s: float
    cache_bytes: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens_per_s(self) -> float:
        return self.batch * self.new_tokens / self.total_s if self.total_s > 0 else float("nan")


@dataclass
class BenchReport:
    device: str
    results: list[BenchResult]

    def best(self) -> BenchResult:
        return max(self.results, key=lambda r: r.total_tokens_per_s)

    def to_dict(self) -> dict[str, Any]:
        return {"geraet": self.device, "ergebnisse": [
            {"name": r.name, "prompt": r.prompt_len, "neu": r.new_tokens, "batch": r.batch,
             "ttft_ms": round(r.ttft_s * 1000, 2), "tokens_pro_s_decode": round(r.decode_tokens_per_s, 1),
             "tokens_pro_s_gesamt": round(r.total_tokens_per_s, 1), "cache_kb": round(r.cache_bytes / 1024, 1), **r.extra}
            for r in self.results]}

    def __str__(self) -> str:
        lines = [f"Inferenz-Messung ({self.device}) – Prompt {self.results[0].prompt_len}, "
                 f"{self.results[0].new_tokens} neue Tokens, Batch {self.results[0].batch}",
                 f"  {'Variante':<22} {'erstes Token':>13} {'Tokens/s (Decode)':>19} {'Tokens/s gesamt':>16} {'Cache':>10}"]
        for r in self.results:
            lines.append(f"  {r.name:<22} {r.ttft_s * 1000:>10.1f} ms {r.decode_tokens_per_s:>19.1f} "
                         f"{r.total_tokens_per_s:>16.1f} {r.cache_bytes / 1024:>7.0f} KB"
                         + (f"   {r.extra['hinweis']}" if "hinweis" in r.extra else ""))
        base = next((r for r in self.results if r.name.startswith("ohne Cache")), None)
        if base and base is not self.best():
            lines.append(f"  → schnellste Variante: {self.best().name} "
                         f"({self.best().total_tokens_per_s / base.total_tokens_per_s:.1f}× gegenüber ohne Cache)")
        return "\n".join(lines)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _once(model, ids: torch.Tensor, g: GenerationConfig, device: torch.device) -> tuple[float, float, float, int]:
    """(Zeit bis zum ersten Token, Decode-Tokens/s, Gesamtzeit, Cache-Bytes) eines Laufs."""
    _sync(device)
    t0 = time.perf_counter()
    first = last = None
    n = 0
    for _ in model.generate_stream(ids, g):
        _sync(device)
        now = time.perf_counter()
        first = first if first is not None else now
        last = now
        n += 1
    total = time.perf_counter() - t0
    ttft = (first - t0) if first is not None else total
    decode = (n - 1) * ids.shape[0] / (last - first) if n > 1 and last > first else float("nan")
    cache = 0
    if g.use_cache and model.supports_cache():
        cache_obj = model.new_cache(g.cache)
        with torch.no_grad():
            model(torch.cat([ids, torch.zeros(ids.shape[0], n, dtype=ids.dtype, device=ids.device)], 1)[:, -model.config.max_seq_len:],
                  cache=cache_obj)
        cache = cache_obj.nbytes()
    return ttft, decode, total, cache


def benchmark_generation(model, prompt_len: int = 32, new_tokens: int = 32, batch: int = 1, runs: int = 3,
                         draft=None, variants: tuple[str, ...] = ("ohne Cache", "mit Cache", "Prompt-Lookup", "Entwurf"),
                         generation: GenerationConfig | None = None, seed: int = 0) -> BenchReport:
    """Misst die Generierung des Modells (decoder_only-Transformer) in den gewählten ``variants``."""
    if not hasattr(model, "generate_stream"):
        raise TypeError("Die Messung braucht ein Sprachmodell (decoder_only-Transformer mit generate_stream).")
    from .speculative import speculative_stream

    device = next(model.parameters()).device
    limit = model.config.max_seq_len
    prompt_len = min(prompt_len, limit - 2)
    new_tokens = max(1, min(new_tokens, limit - prompt_len - 1))
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, model.config.vocab_size, (batch, prompt_len), generator=gen).to(device)
    base = (generation or GenerationConfig()).replace(max_new_tokens=new_tokens, temperature=0.0, eos_token_id=None,
                                                      stop_token_ids=[], min_new_tokens=0)
    results: list[BenchResult] = []
    with torch.no_grad():
        for name in variants:
            if name == "ohne Cache":
                g = base.replace(use_cache=False)
            elif name == "mit Cache":
                g = base.replace(use_cache=True)
            else:
                g = base.replace(use_cache=True)
            if name in ("Prompt-Lookup", "Entwurf"):
                if batch != 1 or not model.supports_cache():
                    continue
                if name == "Entwurf" and draft is None:
                    continue
                if not model.supports_rollback() or (draft is not None and name == "Entwurf" and not draft.supports_rollback()):
                    continue
                times: list[tuple[float, float, float, int]] = []
                spec = None
                for i in range(runs + 1):                                     # erster Lauf = Aufwärmen
                    _sync(device)
                    t0 = time.perf_counter()
                    first = last = None
                    n = 0
                    from .speculative import SpecStats

                    spec = SpecStats()
                    for fresh in speculative_stream(model, ids, draft if name == "Entwurf" else None, 4, g, stats=spec):
                        now = time.perf_counter()
                        first = first if first is not None else now
                        last = now
                        n += len(fresh)
                    total = time.perf_counter() - t0
                    if i:
                        times.append(((first or t0) - t0, (n - 1) / (last - first) if n > 1 and last and last > first
                                      else float("nan"), total, 0))
                med = [statistics.median(col) for col in zip(*times)]
                results.append(BenchResult(name, prompt_len, new_tokens, 1, med[0], med[1], med[2], 0,
                                           {"hinweis": f"{spec.tokens_per_round:.2f} Tokens je Durchlauf, "
                                                       f"{100 * spec.acceptance_rate:.0f} % angenommen"}))
                continue
            runs_data = []
            for i in range(runs + 1):
                row = _once(model, ids, g, device)
                if i:
                    runs_data.append(row)
            med = [statistics.median(col) for col in zip(*runs_data)]
            results.append(BenchResult(name, prompt_len, new_tokens, batch, med[0], med[1], med[2], int(med[3])))
    return BenchReport(str(device), results)


__all__ = ["benchmark_generation", "BenchReport", "BenchResult"]
