"""
ki_baukasten.training.data_utils
================================

Alles, was Daten in Batches verwandelt.

Akzeptierte Datenformen (für ``Trainer.fit`` und ``Trainer.evaluate``)
--------------------------------------------------------------------
* ``(X, y)``-Tupel aus Tensoren               → ``{"inputs": X, "targets": y}``
* ``dict`` aus Tensoren gleicher Länge        → Batches mit denselben Schlüsseln
* ``torch.utils.data.Dataset``                → Elemente als dict oder (x, y)
* ``torch.utils.data.DataLoader``             → wird unverändert genutzt
* einzelner Tensor ``X``                      → ``{"inputs": X}`` (unüberwacht)
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterator, Sequence

import torch
from ..core.errors import ConfigError
from torch.utils.data import DataLoader, Dataset, Sampler, Subset, default_collate


class DictDataset(Dataset):
    """Dataset aus einem ``dict`` von Tensoren (oder verschachtelten dicts) gleicher Länge."""

    def __init__(self, data: dict[str, Any]):
        self.data = data
        self.n = _length(data)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict[str, Any]:
        return _index(self.data, i)


def _length(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.shape[0]
    if isinstance(obj, dict):
        lengths = {_length(v) for v in obj.values()}
        if len(lengths) != 1:
            raise ValueError(f"Alle Einträge müssen gleich lang sein, gefunden: {sorted(lengths)}")
        return lengths.pop()
    if isinstance(obj, (list, tuple)):
        return len(obj)
    raise TypeError(f"Nicht unterstützter Datentyp {type(obj).__name__}")


def _index(obj: Any, i: int) -> Any:
    if isinstance(obj, dict):
        return {k: _index(v, i) for k, v in obj.items()}
    return obj[i]


def collate(items: list[Any]) -> dict[str, Any]:
    """Fasst Elemente zu einem Batch-dict zusammen; (x, y)-Tupel → inputs/targets."""
    first = items[0]
    if isinstance(first, dict):
        return default_collate(items)
    if isinstance(first, (tuple, list)):
        cols = default_collate(items)
        return {"inputs": cols[0], "targets": cols[1]} if len(cols) >= 2 else {"inputs": cols[0]}
    return {"inputs": default_collate(items)}


def as_dataset(data: Any) -> Dataset:
    """Wandelt alle unterstützten Datenformen in ein ``Dataset``."""
    if isinstance(data, Dataset):
        return data
    if isinstance(data, dict):
        return DictDataset(data)
    if isinstance(data, torch.Tensor):
        return DictDataset({"inputs": data})
    if isinstance(data, (tuple, list)) and len(data) == 2 and all(isinstance(d, (torch.Tensor, dict)) for d in data):
        return DictDataset({"inputs": data[0], "targets": data[1]})
    raise TypeError(
        "Daten müssen Dataset, DataLoader, dict von Tensoren, Tensor oder (X, y)-Tupel sein – "
        f"erhalten: {type(data).__name__}."
    )


def split_dataset(ds: Dataset, fraction: float, seed: int | None, strategy: str = "zufall"
                  ) -> tuple[Dataset, Dataset | None]:
    """Teilt einen Validierungsanteil ab: ``zufall`` | ``stratifiziert`` (Klassenanteile gleich) | ``zeitlich``
    (die letzten Beispiele – keine Zukunftsinformation im Training)."""
    from ..data.files import split_indices

    n = len(ds)  # type: ignore[arg-type]
    if strategy == "zufall":
        n_val = int(round(n * fraction))
        if fraction <= 0 or n_val == 0 or n_val >= n:
            return ds, None
        g = torch.Generator().manual_seed(seed if seed is not None else 0)
        perm = torch.randperm(n, generator=g).tolist()
        return Subset(ds, perm[n_val:]), Subset(ds, perm[:n_val])
    labels = class_labels(ds) if strategy == "stratifiziert" else None
    groups = group_labels(ds) if strategy == "gruppe" else None
    if strategy == "gruppe" and groups is None:
        raise ConfigError("validation_strategy 'gruppe' braucht ein Datenfeld 'groups' (eine Gruppen-Nummer je Beispiel) – "
                          "die gewählten Daten haben keins; 'zufall' oder 'stratifiziert' wählen.")
    train, val = split_indices(n, fraction, strategy, labels.tolist() if labels is not None else None,
                               seed if seed is not None else 0, groups.tolist() if groups is not None else None)
    if not val:
        return ds, None
    return Subset(ds, train), Subset(ds, val)


def group_labels(ds: Any) -> torch.Tensor | None:
    """Gruppen-Nummern (Datenfeld ``groups``) eines (Teil-)Datensatzes oder ``None``."""
    if isinstance(ds, Subset):
        inner = group_labels(ds.dataset)
        return inner[list(ds.indices)] if inner is not None else None
    data = getattr(ds, "data", None) if isinstance(ds, DictDataset) else None
    groups = data.get("groups") if isinstance(data, dict) else None
    return groups if isinstance(groups, torch.Tensor) and groups.dim() == 1 else None


def class_labels(ds: Any) -> torch.Tensor | None:
    """Ganzzahlige Klassen-Ziele eines (Teil-)Datensatzes oder ``None``."""
    if isinstance(ds, Subset):
        inner = class_labels(ds.dataset)
        return inner[list(ds.indices)] if inner is not None else None
    data = getattr(ds, "data", None) if isinstance(ds, DictDataset) else None
    targets = data.get("targets") if isinstance(data, dict) else None
    if not isinstance(targets, torch.Tensor) or targets.is_floating_point() or targets.dim() != 1:
        return None
    return targets


def class_weight_tensor(ds: Any, mode: str) -> torch.Tensor | None:
    """Klassengewichte aus den Häufigkeiten: ``ausgeglichen`` = N / (K · n_k), ``wurzel`` = deren Wurzel (milder)."""
    if mode in (None, "keine"):
        return None
    labels = class_labels(ds)
    if labels is None:
        return None
    labels = labels[labels >= 0].long()
    counts = torch.bincount(labels).float()
    present = counts > 0
    weights = torch.ones_like(counts)
    weights[present] = len(labels) / (int(present.sum()) * counts[present])
    if mode == "wurzel":
        weights = weights.sqrt()
    return weights


def to_device(obj: Any, device: torch.device, non_blocking: bool = False) -> Any:
    """Verschiebt Tensoren in (verschachtelten) dicts/Listen auf ``device``."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=non_blocking)
    if isinstance(obj, dict):
        return {k: to_device(v, device, non_blocking) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device, non_blocking) for v in obj)
    return obj


class CurriculumSampler(Sampler[int]):
    """Liefert pro Epoche nur den 'leichtesten' Anteil der Daten (wachsend mit dem Fortschritt).

    Args:
        difficulties: Schwierigkeit je Element (kleiner = leichter).
        progress:     Funktion → Trainingsfortschritt in [0, 1].
    """

    def __init__(self, difficulties: Sequence[float], start_fraction: float, full_after: float,
                 progress: Callable[[], float], shuffle: bool = True, seed: int = 0):
        self.order = sorted(range(len(difficulties)), key=lambda i: difficulties[i])
        self.start, self.full_after, self.progress = start_fraction, full_after, progress
        self.shuffle, self.epoch, self.seed = shuffle, 0, seed

    def fraction(self) -> float:
        p = self.progress()
        if self.full_after <= 0 or p >= self.full_after:
            return 1.0
        return self.start + (1 - self.start) * p / self.full_after

    def __iter__(self) -> Iterator[int]:
        k = max(1, int(math.ceil(len(self.order) * self.fraction())))
        chosen = self.order[:k]
        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed + self.epoch)
            chosen = [chosen[i] for i in torch.randperm(len(chosen), generator=g).tolist()]
        self.epoch += 1
        return iter(chosen)

    def __len__(self) -> int:
        return len(self.order)


def batched_difficulties(ds: Any, strategy: str) -> list[float]:
    """Schwierigkeit **aller** Elemente – bei Tensor-Daten in einem Zug (statt Element für Element in einer Python-Schleife)."""
    source = _tensor_source(ds)
    if source is not None:
        data, mapping = source
        if strategy == "key" and isinstance(data.get("difficulty"), torch.Tensor):
            d = data["difficulty"].float().reshape(data["difficulty"].shape[0], -1)[:, 0]
        elif strategy == "length" and isinstance(data.get("inputs"), torch.Tensor):
            x = data["inputs"]
            if not x.is_floating_point() and x.dim() >= 2:
                d = (x != 0).flatten(1).sum(1).float()
            else:
                d = torch.full((x.shape[0],), float(x.shape[1]) if x.dim() >= 2 else 1.0)
        else:
            d = None
        if d is not None:
            return (d if mapping is None else d[mapping]).tolist()
    return [difficulty_of(ds[i], strategy) for i in range(len(ds))]


def difficulty_of(item: Any, strategy: str) -> float:
    """Schwierigkeit eines Elements für das Curriculum."""
    if strategy == "key":
        if not isinstance(item, dict) or "difficulty" not in item:
            raise ConfigError("Curriculum 'key' braucht ein Feld 'difficulty' in jedem Datenelement – die Daten haben keins; "
                              "eine andere Strategie (z. B. 'length', 'loss') wählen.")
        return float(item["difficulty"])
    x = item["inputs"] if isinstance(item, dict) else item[0]
    if isinstance(x, torch.Tensor):
        if not x.is_floating_point() and x.dim() >= 1:
            return float((x != 0).sum())  # Tokens ≠ 0 (Padding) zählen
        return float(x.shape[0]) if x.dim() >= 1 else 1.0
    return float(len(x))


def find_collate(ds: Any) -> Callable | None:
    """Sucht eine eigene ``collate_fn`` am Dataset (auch durch ``Subset``-Hüllen hindurch)."""
    while ds is not None:
        fn = getattr(ds, "collate_fn", None)
        if fn is not None:
            return fn
        ds = getattr(ds, "dataset", None)
    return None


def _tensor_source(ds: Any) -> tuple[dict, torch.Tensor | None] | None:
    """(Tensor-dict, Index-Abbildung) für ``DictDataset`` und (verschachtelte) ``Subset`` davon – sonst ``None``."""
    mapping = None
    while isinstance(ds, Subset):
        idx = torch.as_tensor(list(ds.indices), dtype=torch.long)
        mapping = idx if mapping is None else idx[mapping]
        ds = ds.dataset
    if not isinstance(ds, DictDataset) or getattr(ds, "collate_fn", None) is not None:
        return None

    def all_tensors(obj: Any) -> bool:
        if isinstance(obj, dict):
            return all(all_tensors(v) for v in obj.values())
        return isinstance(obj, torch.Tensor) and obj.dim() > 0
    return (ds.data, mapping) if all_tensors(ds.data) else None


def as_tensor_dict(ds: Any) -> dict | None:
    """Tensor-dict eines ``DictDataset`` bzw. (verschachtelten) ``Subset`` davon – sonst ``None``."""
    if isinstance(ds, dict):
        return ds
    source = _tensor_source(ds)
    if source is None:
        return None
    data, mapping = source
    return data if mapping is None else _take(data, mapping)


def _take(obj: Any, idx: torch.Tensor) -> Any:
    if isinstance(obj, dict):
        return {k: _take(v, idx) for k, v in obj.items()}
    return obj.index_select(0, idx) if idx.device == obj.device else obj[idx.to(obj.device)]


class TensorBatchLoader(DataLoader):
    """DataLoader für Daten, die als Tensoren im Speicher liegen: holt jeden Batch mit **einem** Index-Zugriff
    je Tensor statt Beispiel für Beispiel zu lesen und wieder zusammenzufügen (bei kleinen Modellen oft der
    größte Zeitfresser). Reihenfolge, Sampler, ``drop_last`` und Länge verhalten sich exakt wie beim
    normalen ``DataLoader``; die Batches sind identisch zu ``default_collate``."""

    def __init__(self, dataset: Dataset, data: dict, mapping: torch.Tensor | None, batch_size: int, shuffle: bool,
                 drop_last: bool, sampler: Sampler | None, pin_memory: bool):
        self._data, self._mapping, self._pin = data, mapping, pin_memory and torch.cuda.is_available()
        super().__init__(dataset, batch_size=batch_size, shuffle=shuffle and sampler is None, drop_last=drop_last,
                         sampler=sampler, collate_fn=collate)

    def __iter__(self):
        batches = iter(self.batch_sampler)
        # wie DataLoader: einen Basis-Seed ziehen → gleicher Zufallsverlauf (Reihenfolge, Dropout …) wie bisher
        torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        for indices in batches:
            idx = torch.as_tensor(indices, dtype=torch.long)
            if self._mapping is not None:
                idx = self._mapping[idx]
            batch = _take(self._data, idx)
            if self._pin:
                batch = pin(batch)
            yield batch


def pin(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: pin(v) for k, v in obj.items()}
    return obj.pin_memory() if isinstance(obj, torch.Tensor) and obj.device.type == "cpu" else obj


def make_loader(data: Any, batch_size: int, shuffle: bool, drop_last: bool = False, num_workers: int = 0,
                pin_memory: bool = False, sampler: Sampler | None = None,
                collate_fn: Callable | None = None) -> DataLoader:
    """Baut einen DataLoader (ein vorhandener DataLoader wird unverändert zurückgegeben).

    Liegen die Daten als Tensoren im Speicher (Standardfall) und laufen keine Hintergrundprozesse, entsteht ein
    ``TensorBatchLoader`` (gleiche Batches, viel weniger Aufwand je Batch).
    """
    if isinstance(data, DataLoader):
        return data
    ds = as_dataset(data)
    source = _tensor_source(ds) if collate_fn is None and num_workers == 0 else None
    if source is not None:
        return TensorBatchLoader(ds, source[0], source[1], batch_size, shuffle, drop_last, sampler, pin_memory)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle and sampler is None, drop_last=drop_last,
                      num_workers=num_workers, pin_memory=pin_memory, sampler=sampler,
                      collate_fn=collate_fn or find_collate(ds) or collate)


class TokenBudgetBatchSampler(Sampler[list[int]]):
    """Batches nach **Token-Budget** statt fester Anzahl: Beispiele ähnlicher Länge werden gruppiert, und
    ``(Anzahl × längstes Beispiel im Batch) ≤ max_tokens``. Der Speicherbedarf je Schritt bleibt gleich, und kaum
    Rechenzeit geht an Auffüllung verloren.

    ``bucket``: Beispiele werden in Gruppen dieser Größe nach Länge sortiert (innerhalb gemischt) – gleiche Längen
    landen im selben Batch, die Reihenfolge der Batches bleibt zufällig."""

    def __init__(self, lengths: Sequence[int], max_tokens: int, shuffle: bool = True, seed: int = 0,
                 bucket: int = 256, drop_last: bool = False):
        if max_tokens < 1:
            raise ConfigError("max_tokens muss mindestens 1 sein.")
        self.lengths = [max(1, int(n)) for n in lengths]
        longest = max(self.lengths, default=1)
        if max_tokens < longest:
            raise ConfigError(f"Token-Budget {max_tokens} ist kleiner als das längste Beispiel ({longest} Tokens) – "
                              f"training.max_tokens_per_batch mindestens auf {longest} setzen.")
        self.max_tokens, self.shuffle, self.seed, self.bucket, self.drop_last = max_tokens, shuffle, seed, bucket, drop_last
        self.epoch = 0
        self._len = len(self._batches())              # Länge der ersten Epoche (spätere können um wenige Batches abweichen)

    def _batches(self) -> list[list[int]]:
        n = len(self.lengths)
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(n, generator=g).tolist() if self.shuffle else list(range(n))
        batches: list[list[int]] = []
        for start in range(0, n, self.bucket):
            chunk = sorted(order[start:start + self.bucket], key=lambda i: self.lengths[i])
            cur: list[int] = []
            cur_max = 0
            for i in chunk:
                new_max = max(cur_max, self.lengths[i])
                if cur and new_max * (len(cur) + 1) > self.max_tokens:
                    batches.append(cur)
                    cur, cur_max, new_max = [], 0, self.lengths[i]
                cur.append(i)
                cur_max = new_max
            if cur and not (self.drop_last and len(cur) * cur_max < self.max_tokens // 2):
                batches.append(cur)
        if self.shuffle:
            perm = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in perm]
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        batches = self._batches()
        self.epoch += 1
        return iter(batches)

    def __len__(self) -> int:
        return self._len


def sequence_lengths(ds: Any) -> list[int] | None:
    """Länge (ohne Auffüllung) jedes Elements – aus ``attention_mask`` oder ``inputs ≠ 0`` – oder ``None``."""
    source = _tensor_source(ds)
    if source is None:
        return None
    data, mapping = source
    if isinstance(data.get("attention_mask"), torch.Tensor):
        lens = data["attention_mask"].flatten(1).sum(1)
    elif isinstance(data.get("inputs"), torch.Tensor) and not data["inputs"].is_floating_point() and data["inputs"].dim() >= 2:
        lens = (data["inputs"] != 0).flatten(1).sum(1)
    elif isinstance(data.get("inputs"), torch.Tensor) and data["inputs"].dim() >= 2:
        lens = torch.full((data["inputs"].shape[0],), data["inputs"].shape[1])
    else:
        return None
    return (lens if mapping is None else lens[mapping]).tolist()


def make_folds(n: int, k: int, strategy: str = "zufall", labels: torch.Tensor | None = None,
               groups: torch.Tensor | None = None, seed: int = 0) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """``k`` Aufteilungen ``(Training, Validierung)`` für die Kreuzvalidierung.

    * ``zufall``       – zufällige, gleich große Teile
    * ``stratifiziert``– Klassenanteile in jedem Teil gleich (ohne ganzzahlige Ziele: zufällig)
    * ``gruppe``       – jede Gruppe liegt ganz in genau einem Validierungsteil (Datenfeld ``groups``)
    * ``zeitlich``     – **vorwärts gerichtet**: ``k + 1`` zusammenhängende Blöcke; Teil i trainiert auf den Blöcken
      0…i und validiert auf Block i + 1 – nie Zukunft im Training
    """
    if k < 2 or k > n:
        raise ValueError(f"k muss zwischen 2 und der Anzahl Beispiele ({n}) liegen.")
    g = torch.Generator().manual_seed(seed)
    everything = torch.arange(n)
    if strategy == "zeitlich":
        if n < k + 1:
            raise ValueError(f"Zeitliche Aufteilung braucht mindestens k + 1 = {k + 1} Beispiele.")
        bounds = [round(i * n / (k + 1)) for i in range(k + 2)]
        return [(everything[:bounds[i + 1]], everything[bounds[i + 1]:bounds[i + 2]]) for i in range(k)]
    if strategy == "gruppe":
        if groups is None:
            raise ValueError("Aufteilung 'gruppe' braucht ein Datenfeld 'groups' (eine Gruppen-Nummer je Beispiel).")
        ids = groups.tolist()
        members: dict[Any, list[int]] = {}
        for i, gid in enumerate(ids):
            members.setdefault(gid, []).append(i)
        if len(members) < k:
            raise ValueError(f"Nur {len(members)} Gruppen – für k={k} Teile braucht es mindestens {k}.")
        order = torch.randperm(len(members), generator=g).tolist()
        names = [list(members)[i] for i in order]
        names.sort(key=lambda name: -len(members[name]))                     # große Gruppen zuerst, dann ausgleichen
        parts: list[list[int]] = [[] for _ in range(k)]
        for name in names:
            min(parts, key=len).extend(members[name])
        val = [torch.tensor(sorted(p)) for p in parts]
    elif strategy == "stratifiziert" and labels is not None:
        parts = [[] for _ in range(k)]
        offset = 0
        for cls in labels.unique().tolist():
            idx = (labels == cls).nonzero().squeeze(1)
            idx = idx[torch.randperm(len(idx), generator=g)].tolist()
            for j, i in enumerate(idx):
                parts[(offset + j) % k].append(i)
            offset += len(idx)
        val = [torch.tensor(sorted(p)) for p in parts]
    else:
        perm = torch.randperm(n, generator=g)
        val = [perm[i::k] for i in range(k)]
    out = []
    for v in val:
        keep = torch.ones(n, dtype=torch.bool)
        keep[v] = False
        out.append((everything[keep], v))
    return out
