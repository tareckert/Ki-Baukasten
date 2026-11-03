"""
ki_baukasten.data.dedup
=======================

**Duplikate in Texten finden und entfernen** – exakte und *fast gleiche* (MinHash + LSH, Broder 1997).

Warum: Doppelte Texte lassen ein Sprachmodell auswendig lernen, verfälschen die Bewertung (Testtexte stehen im
Training) und verschwenden Rechenzeit. Exakte Dubletten sind leicht zu finden; fast gleiche (ein Wort anders, anderes
Datum, Kopfzeile) brauchen MinHash: aus den Wort-Gruppen („Shingles“) jedes Textes wird eine kurze Signatur gebildet; die
Signaturen ähnlicher Texte stimmen in etwa dem Jaccard-Anteil der Gruppen überein. Locality-Sensitive Hashing (Bänder)
vermeidet den Vergleich jedes Paars.

::

    kept, report = deduplicate(texte, threshold=0.8)
    texte = [texte[i] for i in kept]
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import torch

_P = (1 << 31) - 1          # Mersenne-Primzahl: a·h + b bleibt in int64


def _shingle_hashes(text: str, shingle: int) -> list[int]:
    words = text.lower().split()
    if len(words) < shingle:
        grams = [" ".join(words)] if words else [""]
    else:
        grams = [" ".join(words[i:i + shingle]) for i in range(len(words) - shingle + 1)]
    return [int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little") % _P for g in set(grams)]


def minhash_signatures(texts: list[str], num_perm: int = 64, shingle: int = 3, seed: int = 1) -> torch.Tensor:
    """MinHash-Signaturen ``[Anzahl Texte, num_perm]`` (int64). Gleiche Texte → gleiche Signatur, unabhängig von Rechner/Prozess."""
    g = torch.Generator().manual_seed(seed)
    a = torch.randint(1, _P, (num_perm, 1), generator=g, dtype=torch.int64)
    b = torch.randint(0, _P, (num_perm, 1), generator=g, dtype=torch.int64)
    sigs = []
    for t in texts:
        h = torch.tensor(_shingle_hashes(t, shingle), dtype=torch.int64).unsqueeze(0)
        sigs.append(((a * h + b) % _P).min(dim=1).values)
    return torch.stack(sigs) if sigs else torch.zeros(0, num_perm, dtype=torch.int64)


def estimated_jaccard(sig_a: torch.Tensor, sig_b: torch.Tensor) -> float:
    return float((sig_a == sig_b).float().mean())


@dataclass
class DedupReport:
    total: int
    kept: int
    exact: int = 0
    near: int = 0
    groups: list[list[int]] = field(default_factory=list)      # Gruppen fast gleicher Texte (Indizes)

    def __str__(self) -> str:
        return (f"Deduplizierung: {self.total} Texte → {self.kept} behalten "
                f"({self.exact} exakte, {self.near} fast gleiche Dubletten in {len(self.groups)} Gruppen entfernt)")


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)                # der früheste Text bleibt Vertreter


def near_duplicate_groups(texts: list[str], threshold: float = 0.8, num_perm: int = 64, shingle: int = 3,
                          seed: int = 1) -> list[list[int]]:
    """Gruppen (≥ 2 Indizes) von Texten mit geschätzter Ähnlichkeit ≥ ``threshold`` – mit LSH-Bändern, ohne alle Paare."""
    n = len(texts)
    if n < 2:
        return []
    sigs = minhash_signatures(texts, num_perm, shingle, seed)
    # Bänder so wählen, dass die Schwelle der Kurve (1/b)^(1/r) entspricht
    best, bands = 1e9, 1
    for b in range(1, num_perm + 1):
        if num_perm % b == 0:
            r = num_perm // b
            best_here = abs((1 / b) ** (1 / r) - threshold)
            if best_here < best:
                best, bands = best_here, b
    rows = num_perm // bands
    uf = _UnionFind(n)
    for band in range(bands):
        buckets: dict[tuple[int, ...], list[int]] = {}
        for i in range(n):
            buckets.setdefault(tuple(sigs[i, band * rows:(band + 1) * rows].tolist()), []).append(i)
        for members in buckets.values():
            for j in members[1:]:
                if estimated_jaccard(sigs[members[0]], sigs[j]) >= threshold:
                    uf.union(members[0], j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    return [g for g in groups.values() if len(g) > 1]


def deduplicate(texts: list[str], threshold: float | None = 0.8, num_perm: int = 64, shingle: int = 3,
                seed: int = 1) -> tuple[list[int], DedupReport]:
    """Indizes der zu behaltenden Texte (jeweils der erste einer Gruppe) und ein Bericht.

    ``threshold=None``: nur **exakte** Dubletten (nach Normalisierung von Groß-/Kleinschreibung und Leerraum) entfernen."""
    seen: dict[str, int] = {}
    keep = []
    exact = 0
    for i, t in enumerate(texts):
        key = " ".join(t.lower().split())
        if key in seen:
            exact += 1
        else:
            seen[key] = i
            keep.append(i)
    near_groups: list[list[int]] = []
    removed_near = 0
    if threshold is not None and len(keep) > 1:
        sub = [texts[i] for i in keep]
        drop: set[int] = set()
        for g in near_duplicate_groups(sub, threshold, num_perm, shingle, seed):      # Signaturen nur einmal berechnen
            near_groups.append([keep[k] for k in g])
            removed_near += len(g) - 1
            drop.update(keep[k] for k in g[1:])
        keep = [i for i in keep if i not in drop]
    return keep, DedupReport(len(texts), len(keep), exact, removed_near, near_groups)


__all__ = ["deduplicate", "near_duplicate_groups", "minhash_signatures", "estimated_jaccard", "DedupReport"]
