"""
ki_baukasten.inference.prefix
=============================

**Präfix-Cache** – gemeinsame Prompt-Anfänge (System-Prompt, Gesprächsverlauf, Few-Shot-Beispiele) werden nur **einmal**
berechnet. Eine neue Anfrage übernimmt den fertigen KV-Cache des längsten gemeinsamen Anfangs und rechnet nur den Rest.

Funktioniert für Modelle mit reinen Attention-Caches (Rückkürzen möglich); bei rekurrenten Mixern (SSM, RNN, Retention)
wird nur ein *vollständig identischer* Präfix wiederverwendet.

Speicher: begrenzt durch ``max_bytes`` (LRU – die am längsten ungenutzten Einträge fliegen zuerst raus).
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import torch

from ..components.cache import CacheError, KVCacheConfig, ModelCache


@dataclass
class PrefixStats:
    lookups: int = 0
    hits: int = 0
    tokens_reused: int = 0
    tokens_computed: int = 0
    evictions: int = 0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0

    @property
    def reuse_share(self) -> float:
        total = self.tokens_reused + self.tokens_computed
        return self.tokens_reused / total if total else 0.0


@dataclass
class _Entry:
    tokens: tuple[int, ...]
    cache: ModelCache
    nbytes: int
    used: float = field(default_factory=time.monotonic)


class PrefixCache:
    """LRU-Speicher fertiger Prompt-Caches (siehe Modul-Doku)."""

    def __init__(self, max_bytes: int = 256 * 2 ** 20, min_tokens: int = 4):
        self.max_bytes, self.min_tokens = int(max_bytes), int(min_tokens)
        self._entries: "OrderedDict[tuple[int, ...], _Entry]" = OrderedDict()
        self._lock = threading.Lock()
        self.stats = PrefixStats()

    @property
    def nbytes(self) -> int:
        return sum(e.nbytes for e in self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    @staticmethod
    def _common(a: tuple[int, ...], b: list[int]) -> int:
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def _best(self, tokens: list[int]) -> tuple[_Entry | None, int]:
        best, best_n = None, 0
        for e in self._entries.values():
            n = self._common(e.tokens, tokens)
            if n < len(e.tokens) and not e.cache.is_croppable():
                continue                                     # rekurrent: nur vollständig identische Präfixe nutzbar
            if n > best_n:
                best, best_n = e, n
        return best, best_n

    def prefill(self, model, tokens: list[int], cache_cfg: KVCacheConfig | dict | None = None,
                device: torch.device | None = None) -> tuple[ModelCache, torch.Tensor, int]:
        """Cache mit **allen** ``tokens`` + Logits der letzten Position + Anzahl wiederverwendeter Tokens.

        Mindestens das letzte Token wird immer neu berechnet (liefert die Logits)."""
        if not tokens:
            raise ValueError("Leerer Prompt.")
        device = device or next(model.parameters()).device
        reuse, cache = 0, None
        with self._lock:
            self.stats.lookups += 1
            entry, n = self._best(tokens)
            n = min(n, len(tokens) - 1)
            if entry is not None and n >= self.min_tokens:
                cache = entry.cache.clone()
                try:
                    cache.drop_last(cache.seen - n)
                    reuse = n
                except CacheError:
                    cache, reuse = None, 0
                entry.used = time.monotonic()
                self._entries.move_to_end(entry.tokens)
                if reuse:
                    self.stats.hits += 1
        if cache is None:
            cache = model.new_cache(cache_cfg)
        rest = torch.tensor([tokens[reuse:]], device=device)
        with torch.no_grad():
            was = model.training
            model.eval()
            try:
                logits = model(rest, cache=cache)[:, -1, :].float()
            finally:
                model.train(was)
        with self._lock:
            self.stats.tokens_reused += reuse
            self.stats.tokens_computed += len(tokens) - reuse
        self._store(tokens, cache)
        return cache, logits, reuse

    def _store(self, tokens: list[int], cache: ModelCache) -> None:
        key = tuple(tokens)
        if len(key) < self.min_tokens:
            return
        snapshot = cache.clone()
        size = snapshot.nbytes()
        if size > self.max_bytes:
            return
        with self._lock:
            # Ein bestehender Eintrag, der Anfang des neuen ist, wird durch den längeren ersetzt.
            for k in [k for k in self._entries if len(k) <= len(key) and key[:len(k)] == k]:
                del self._entries[k]
            self._entries[key] = _Entry(key, snapshot, size)
            while self.nbytes > self.max_bytes and len(self._entries) > 1:
                self._entries.popitem(last=False)
                self.stats.evictions += 1
