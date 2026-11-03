"""
ki_baukasten.data.packing
=========================

**Sequenz-Packing**: viele kurze Dokumente zu Zeilen fester Länge zusammenfassen, statt jedes einzeln mit Padding
aufzufüllen. Bei Sprachmodellen mit vielen kurzen Texten gehen sonst oft 50–90 % der Rechenzeit an Auffüllzeichen.

Jede Zeile bekommt zusätzlich ``doc_ids`` (Dokument-Nummer je Position, Auffüllung = −1):

* im Training wird der Verlust an **Dokumentgrenzen** ausgeblendet (das erste Token eines Dokuments soll nicht aus dem
  Ende des vorigen vorhergesagt werden) – das macht ``CausalLM`` automatisch, sobald ``doc_ids`` im Batch stehen;
* ``components.attention.document_attention`` lässt die Self-Attention innerhalb des Dokuments bleiben.

Strategien: ``best_fit`` (First-Fit-Decreasing: ganze Dokumente, wenig Auffüllung; zu lange Dokumente werden in
Stücke geteilt) und ``concat`` (ein Strom, an beliebiger Stelle in Zeilen geschnitten – keine Auffüllung, Dokumente
dürfen über Zeilengrenzen reichen).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass
class PackingStats:
    rows: int
    documents: int
    tokens: int
    capacity: int

    @property
    def utilization(self) -> float:
        return self.tokens / self.capacity if self.capacity else 0.0

    def __str__(self) -> str:
        return (f"Packing: {self.documents} Dokumente → {self.rows} Zeilen, {self.utilization * 100:.1f} % belegt "
                f"({self.tokens} von {self.capacity} Plätzen)")


def _as_list(doc: object) -> list[int]:
    return doc.tolist() if isinstance(doc, torch.Tensor) else list(doc)    # type: ignore[arg-type]


def pack_documents(docs: Sequence[Sequence[int] | torch.Tensor], row_len: int, eos_id: int | None = None, pad_id: int = 0,
                   strategy: str = "best_fit", drop_last: bool = False) -> tuple[dict[str, torch.Tensor], PackingStats]:
    """Dokumente (Token-Listen) zu Zeilen der Länge ``row_len`` packen.

    Returns:
        ``({"inputs": [N, row_len], "doc_ids": [N, row_len], "attention_mask": [N, row_len]}, Statistik)`` –
        ``doc_ids`` zählen je Zeile ab 0, Auffüllung hat −1, ``attention_mask`` ist dort ``False``.
    """
    if row_len < 2:
        raise ValueError("row_len muss mindestens 2 sein.")
    if strategy not in ("best_fit", "concat"):
        raise ValueError("strategy: 'best_fit' oder 'concat'.")
    seqs = []
    for d in docs:
        ids = _as_list(d)
        if eos_id is not None:
            ids = ids + [eos_id]
        if ids:
            seqs.append(ids)
    rows: list[list[tuple[int, list[int]]]] = []           # je Zeile: [(Dokument-Nr., Tokens), …]
    if strategy == "concat":
        stream = [(k, t) for k, ids in enumerate(seqs) for t in ids]
        for start in range(0, len(stream), row_len):
            chunk = stream[start:start + row_len]
            if drop_last and len(chunk) < row_len:
                break
            row: list[tuple[int, list[int]]] = []
            for k, t in chunk:
                if row and row[-1][0] == k:
                    row[-1][1].append(t)
                else:
                    row.append((k, [t]))
            rows.append(row)
    else:
        pieces = []
        for k, ids in enumerate(seqs):
            for start in range(0, len(ids), row_len):          # zu lange Dokumente in Stücke teilen
                pieces.append((k, ids[start:start + row_len]))
        pieces.sort(key=lambda p: -len(p[1]))
        free: list[int] = []
        by_free: dict[int, list[int]] = {}
        for k, piece in pieces:
            need = len(piece)
            target = None
            for cap in range(need, row_len + 1):               # kleinste Lücke, die passt (Best-Fit)
                if by_free.get(cap):
                    target = by_free[cap].pop()
                    break
            if target is None:
                rows.append([])
                free.append(row_len)
                target = len(rows) - 1
            rows[target].append((k, piece))
            free[target] -= need
            by_free.setdefault(free[target], []).append(target)
        if drop_last and rows:
            rows = [r for r in rows if sum(len(t) for _, t in r) >= row_len] or rows
    n = len(rows)
    inputs = torch.full((n, row_len), pad_id, dtype=torch.long)
    doc_ids = torch.full((n, row_len), -1, dtype=torch.long)
    mask = torch.zeros((n, row_len), dtype=torch.bool)
    tokens = 0
    for r, row in enumerate(rows):
        pos = 0
        for local, (_, toks) in enumerate(row):
            inputs[r, pos:pos + len(toks)] = torch.tensor(toks, dtype=torch.long)
            doc_ids[r, pos:pos + len(toks)] = local
            mask[r, pos:pos + len(toks)] = True
            pos += len(toks)
        tokens += pos
    stats = PackingStats(n, len(seqs), tokens, n * row_len)
    return {"inputs": inputs, "doc_ids": doc_ids, "attention_mask": mask}, stats


__all__ = ["pack_documents", "PackingStats"]
