"""
ki_baukasten.data.lm_data
=========================

Datensätze für **Sprachmodelle mit großen Korpora**:

* ``packed_text`` – Dokumente trennen (optional Duplikate entfernen), tokenisieren (mit Zwischenspeicher) und **packen**
  (``data.packing``): kaum Auffüllung, Verlust und Attention bleiben an Dokumentgrenzen sauber;
* ``memmap_tokens`` – vorab tokenisierte Datei (``write_token_file``), die per **Memory-Map** gelesen wird: nichts wird
  ins RAM geladen, beliebig große Korpora; Fenster werden erst beim Zugriff gelesen.
"""

from __future__ import annotations

import ctypes
import mmap
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from ..core import BaseConfig, Level, Param, T
from .packing import pack_documents
from .tokenizers import KINDS as TOKENIZERS
from .types import DatasetBundle

DTYPES = {"uint16": (torch.int16, 2), "int32": (torch.int32, 4), "int64": (torch.int64, 8)}      # uint16 liegt als int16 vor (Bits gleich)


class PackedTextConfig(BaseConfig):
    __title__ = "Gepackter Text (Sprachmodell)"
    text = Param(None, type=str, tooltip=T("Eigener Text (None = eingebauter Beispieltext).", "Trainingsmaterial.", "Beliebiger Text."))
    path = Param(None, type=str, tooltip=T("Textdatei (UTF-8) statt 'text'.", "Eigene Korpora.", "z. B. korpus.txt."))
    separator = Param("\n\n", tooltip=T(
        "Trennzeichen zwischen Dokumenten (Leerzeile; '\\n' = eine Zeile je Dokument).",
        "Jedes Dokument wird einzeln tokenisiert und mit Ende-Token abgeschlossen.", "'\\n\\n' oder '\\n'."))
    seq_len = Param(64, min=2, tooltip=T("Kontextlänge je Zeile (Eingabe; Ziele sind um eins verschoben).", "Länge der Trainingszeilen.", "64–2048."))
    packing = Param("best_fit", choices={
        "best_fit": "ganze Dokumente in Zeilen einpassen (wenig Auffüllung, lange Dokumente werden geteilt)",
        "concat": "ein Strom, an beliebiger Stelle in Zeilen geschnitten (keine Auffüllung)"},
        tooltip=T("Wie Dokumente zu Zeilen zusammengefasst werden.", "Ohne Packing gehen bei kurzen Dokumenten "
                  "oft die meisten Rechenschritte an Auffüllzeichen.", "best_fit."))
    tokenizer = Param("bytebpe", choices=TOKENIZERS, tooltip=T(
        "Tokenizer.", "bytebpe kennt jedes Zeichen (kein <unk>) und hat echte Spezial-Tokens.", "bytebpe für echte Korpora."))
    vocab_size = Param(500, min=8, tooltip=T("Vokabulargröße (wort/bpe/bytebpe).", "Größer = kürzere Folgen.", "500–32.000."))
    dedup = Param("keine", choices={"keine": "nicht prüfen", "exakt": "exakte Dubletten entfernen",
                                    "fast_gleich": "exakte und fast gleiche Dokumente entfernen (MinHash)"},
                  tooltip=T("Doppelte Dokumente entfernen.", "Dubletten lassen das Modell auswendig lernen und verfälschen "
                            "die Bewertung.", "fast_gleich bei Web-/Sammeltexten."))
    dedup_threshold = Param(0.8, min=0.1, max=1.0, tooltip=T(
        "Ähnlichkeit (Jaccard der Wortgruppen), ab der Dokumente als fast gleich gelten.", "Höher = nur sehr ähnliche.", "0.7–0.9."),
        level=Level.ADVANCED)
    min_doc_tokens = Param(1, min=1, tooltip=T("Kürzere Dokumente verwerfen.", "Sehr kurze Fetzen bringen kaum Lernsignal.", "1–16."),
                           level=Level.ADVANCED)
    cache = Param(False, tooltip=T(
        "Tokenizer und Token-IDs im Zwischenspeicher ablegen (runtime.cache_dir).", "Große Korpora starten beim nächsten Mal sofort.",
        "an bei großen Texten."), level=Level.ADVANCED, on=True)


def load_packed_text(a: PackedTextConfig) -> DatasetBundle:
    from .dedup import deduplicate
    from .datasets import BEISPIELTEXT
    from .token_cache import tokenize_cached
    from .tokenizers import make_tokenizer

    text = Path(a.path).read_text(encoding="utf-8") if a.path else (a.text or BEISPIELTEXT * 8)
    sep = a.separator.replace("\\n", "\n")
    docs = [d.strip() for d in text.split(sep)] if sep else [text]
    docs = [d for d in docs if d]
    report = None
    if a.dedup != "keine" and len(docs) > 1:
        kept, report = deduplicate(docs, a.dedup_threshold if a.dedup == "fast_gleich" else None)
        docs = [docs[i] for i in kept]
    if not docs:
        raise ValueError("Keine Dokumente im Text (Trennzeichen prüfen: data.separator).")
    corpus = sep.join(docs) if sep else text
    tok, _, _ = tokenize_cached(corpus, a.tokenizer, a.vocab_size, a.cache) if a.cache else (make_tokenizer(a.tokenizer, corpus, a.vocab_size), None, False)
    if a.tokenizer == "bytebpe":
        eos = tok.add_special_tokens(["<|eos|>"])[0]
    else:
        eos = tok.vocab_size                                   # zusätzliche ID hinter dem Vokabular
    ids = [tok.encode(d) for d in docs]
    ids = [x for x in ids if len(x) >= a.min_doc_tokens]
    data, stats = pack_documents(ids, a.seq_len + 1, eos_id=eos, pad_id=0, strategy=a.packing)
    info: dict[str, Any] = {"tokenizer": tok, "vocab_size": max(tok.vocab_size, eos + 1), "seq_len": a.seq_len + 1,
                            "task": "language_modeling", "eos_token_id": eos, "packing": str(stats)}
    if report is not None:
        info["dedup"] = str(report)
    return DatasetBundle(data, info=info)


# ---------------------------------------------------------------------------------------------- Memory-Map
def write_token_file(ids: torch.Tensor | list[int], path: str | Path, dtype: str = "int32") -> int:
    """Token-IDs als rohe Binärdatei schreiben (für ``memmap_tokens``) → Anzahl Tokens."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype '{dtype}' unbekannt. Erlaubt: {', '.join(DTYPES)}.")
    t = torch.as_tensor(ids, dtype=torch.long)
    if dtype == "uint16" and (int(t.min()) < 0 or int(t.max()) > 65535):
        raise ValueError("uint16 reicht nur für IDs 0…65535 – int32 verwenden.")
    if dtype == "uint16":
        t = torch.where(t > 32767, t - 65536, t)                   # gleiche 16 Bits, als vorzeichenbehaftet gespeichert
    raw = t.to(DTYPES[dtype][0]).contiguous()
    data = ctypes.string_at(raw.data_ptr(), raw.numel() * raw.element_size())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)
    return int(t.numel())


class MemmapWindows(Dataset):
    """Fenster ``[seq_len + 1]`` aus einer Token-Datei – gelesen per Memory-Map, nichts davon liegt im RAM."""

    def __init__(self, path: str | Path, dtype: str = "int32", seq_len: int = 64, stride: int = 64):
        if dtype not in DTYPES:
            raise ValueError(f"dtype '{dtype}' unbekannt. Erlaubt: {', '.join(DTYPES)}.")
        self.path, self.dtype, self.seq_len, self.stride = str(path), dtype, seq_len, stride
        self._signed, self._width = DTYPES[dtype]
        size = Path(path).stat().st_size
        self.n_tokens = size // self._width
        self.length = max(0, (self.n_tokens - (seq_len + 1)) // stride + 1)
        self._mm: mmap.mmap | None = None
        self._tensor: torch.Tensor | None = None

    def _open(self) -> torch.Tensor:
        if self._tensor is None:
            with open(self.path, "rb") as f:
                self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)     # kopierend-beim-Schreiben: Datei bleibt unberührt
            self._tensor = torch.frombuffer(self._mm, dtype=self._signed)
        return self._tensor

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        if not 0 <= i < self.length:
            raise IndexError(i)
        start = i * self.stride
        window = self._open()[start:start + self.seq_len + 1].to(torch.long)
        if self.dtype == "uint16":
            window = window & 0xFFFF
        return {"inputs": window}

    def __getstate__(self) -> dict[str, Any]:                  # für DataLoader-Arbeitsprozesse: Map dort neu öffnen
        state = self.__dict__.copy()
        state["_mm"], state["_tensor"] = None, None
        return state


class MemmapTokensConfig(BaseConfig):
    __title__ = "Vorab tokenisierte Datei (Memory-Map)"
    path = Param("tokens.bin", tooltip=T("Binärdatei mit Token-IDs (siehe write_token_file).", "Beliebig große Korpora ohne RAM.", "tokens.bin."))
    dtype = Param("int32", choices=list(DTYPES), tooltip=T("Zahlentyp der IDs in der Datei.", "uint16 spart Platz bei Vokabular ≤ 65 536.", "int32."))
    seq_len = Param(64, min=2, tooltip=T("Kontextlänge (Fenster = seq_len + 1).", "Länge der Trainingszeilen.", "64–2048."))
    stride = Param(64, min=1, tooltip=T("Schrittweite der Fenster.", "Gleich seq_len = ohne Überlappung.", "seq_len."))
    vocab_size = Param(None, type=int, min=2, tooltip=T("Vokabulargröße (None = größte ID + 1, einmal ermittelt).", "Größe der Einbettung.", "None."))
    eos_token_id = Param(None, type=int, nullable=True, tooltip=T("Ende-Token (für Generierung).", "Optional.", "None."), level=Level.ADVANCED)


def load_memmap_tokens(a: MemmapTokensConfig) -> DatasetBundle:
    ds = MemmapWindows(a.path, a.dtype, a.seq_len, a.stride)
    if len(ds) == 0:
        raise ValueError(f"Die Datei '{a.path}' hat zu wenige Tokens für seq_len={a.seq_len}.")
    vocab = a.vocab_size
    if vocab is None:
        top = 0
        for i in range(0, len(ds), max(1, len(ds) // 256)):          # Stichprobe über die Datei
            top = max(top, int(ds[i]["inputs"].max()))
        vocab = top + 1
    info = {"vocab_size": int(vocab), "seq_len": a.seq_len + 1, "task": "language_modeling"}
    if a.eos_token_id is not None:
        info["eos_token_id"] = a.eos_token_id
    return DatasetBundle(ds, info=info)


__all__ = ["PackedTextConfig", "load_packed_text", "MemmapTokensConfig", "load_memmap_tokens", "MemmapWindows", "write_token_file"]
