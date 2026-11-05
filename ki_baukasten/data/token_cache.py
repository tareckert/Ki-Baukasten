"""
ki_baukasten.data.token_cache
=============================

**Tokenisierungs-Zwischenspeicher**: Das Training eines Tokenizers und das Kodieren großer Texte dauern lange – und
sind bei unverändertem Text und gleichen Einstellungen immer dasselbe Ergebnis. Der Zwischenspeicher legt Tokenizer
und IDs unter einem Hash aus Text, Art und Vokabulargröße ab (``runtime.cache_dir``/tokens) und liest sie beim
nächsten Mal in Millisekunden zurück. Ändert sich irgendetwas, ändert sich der Schlüssel – nie ein veralteter Treffer.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch


def token_cache_key(text: str, kind: str, vocab_size: int, extra: str = "") -> str:
    h = hashlib.sha256()
    h.update(f"{kind}|{vocab_size}|{extra}|".encode())
    h.update(text.encode("utf-8", errors="surrogatepass"))
    return h.hexdigest()[:32]


def cache_file(key: str, cache_dir: str | Path | None = None) -> Path:
    from ..core.offline import cache_root

    base = Path(cache_dir) if cache_dir else Path(cache_root())
    return base / "tokens" / f"{key}.pt"


def tokenize_cached(text: str, kind: str, vocab_size: int, cache: bool = True, cache_dir: str | Path | None = None,
                    extra: str = "") -> tuple[Any, torch.Tensor, bool]:
    """(Tokenizer, IDs als LongTensor, aus_dem_Speicher). Bei ``cache=False`` wird immer neu gerechnet."""
    from ..core.safeio import atomic_save, safe_load
    from .tokenizers import make_tokenizer, tokenizer_from_dict

    path = cache_file(token_cache_key(text, kind, vocab_size, extra), cache_dir) if cache else None
    if path is not None and path.exists():
        try:
            blob = safe_load(path, what="Token-Zwischenspeicher")
            return tokenizer_from_dict(blob["tokenizer"]), blob["ids"].long(), True
        except Exception:  # noqa: BLE001 - beschädigter Eintrag: neu berechnen und überschreiben
            path.unlink(missing_ok=True)
    tok = make_tokenizer(kind, text, vocab_size)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    if path is not None:
        atomic_save({"tokenizer": tok.to_dict(), "ids": ids.to(torch.int32)}, path)
    return tok, ids, False


__all__ = ["tokenize_cached", "token_cache_key", "cache_file"]
