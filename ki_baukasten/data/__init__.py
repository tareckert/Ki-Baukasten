"""
ki_baukasten.data
=================

Datensätze (Registry ``dataset``): synthetische Beispielaufgaben für jede
Modellart sowie Lader für eigene CSV-, Text- und Tensor-Dateien.
"""

from .datasets import BEISPIELTEXT, DATASETS, CharTokenizer, DatasetBundle, GraphDataset, sample_distribution
from .tensors import infer_info, make_bundle
from .tensors import register as _register_tensors

_register_tensors()                     # Datensatz 'tensors' (Daten direkt aus dem Speicher)

__all__ = ["DATASETS", "DatasetBundle", "CharTokenizer", "GraphDataset", "BEISPIELTEXT", "sample_distribution",
           "infer_info", "make_bundle"]
