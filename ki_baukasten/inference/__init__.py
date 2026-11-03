"""
ki_baukasten.inference
======================

**Inferenz-Stack** für Sprachmodelle:

* ``engine``      – Warteschlange, Streaming, Abbruch, Zeitlimit (``InferenceEngine``)
* ``prefix``      – Präfix-Cache gemeinsamer Prompt-Anfänge (``PrefixCache``)
* ``speculative`` – spekulatives Dekodieren mit Entwurfsmodell oder Prompt-Lookup
* ``bench``       – Messung: Zeit bis zum ersten Token, Tokens pro Sekunde, Cache-Größe
"""

from .engine import EngineBusy, GenerationRequest, InferenceEngine, Job
from .prefix import PrefixCache
from .speculative import SpecStats, speculative_generate, speculative_stream

__all__ = ["InferenceEngine", "GenerationRequest", "Job", "EngineBusy", "PrefixCache", "SpecStats", "speculative_generate",
           "speculative_stream"]
