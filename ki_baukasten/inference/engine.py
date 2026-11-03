"""
ki_baukasten.inference.engine
=============================

**Inferenz-Engine** – ein Arbeitsfaden mit begrenzter Warteschlange, Streaming, Abbruch und Zeitlimit; die Grundlage für
den HTTP-Dienst (OpenAI-kompatible Schnittstelle) und die Oberflächen.

* **Begrenzt**: ist die Warteschlange voll, wird sofort abgelehnt (``EngineBusy`` → HTTP 503) statt unbegrenzt zu puffern.
* **Streaming**: ``job.stream()`` liefert Token-IDs, sobald sie entstehen (Zeit bis zum ersten Token = ``job.ttft``).
* **Stopp-Folgen**: mehrere Token-Folgen beenden die Ausgabe; sie selbst erscheinen nicht im Ergebnis.
* **Beschleuniger**: Präfix-Cache (gemeinsame Prompt-Anfänge einmal rechnen) und spekulatives Dekodieren (Prompt-Lookup
  oder Entwurfsmodell) – beides ändert das Ergebnis nicht, nur die Geschwindigkeit.
* Nur **ein** Arbeitsfaden benutzt das Modell (PyTorch-Module sind nicht für gleichzeitige Aufrufe gedacht); parallele
  Anfragen werden der Reihe nach bedient.
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch

from ..models.transformer import GenerationConfig
from .prefix import PrefixCache
from .speculative import SpecStats, speculative_stream


class EngineBusy(RuntimeError):
    """Die Warteschlange ist voll."""


@dataclass
class GenerationRequest:
    prompt_ids: list[int]
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    stop_sequences: tuple[tuple[int, ...], ...] = ()
    max_seconds: float | None = None
    speculative: str = "aus"                  # aus | lookup | entwurf
    use_prefix_cache: bool = True


_IDS = itertools.count(1)
_END = object()


class Job:
    """Eine Anfrage in der Engine: Zustand, Tokens, Zeiten."""

    def __init__(self, request: GenerationRequest):
        self.id = next(_IDS)
        self.request = request
        self.status = "wartet"                 # wartet | läuft | fertig | abgebrochen | fehler
        self.finish_reason: str | None = None  # stop | length | zeit | abgebrochen | fehler
        self.error: str | None = None
        self.tokens: list[int] = []
        self.created = time.monotonic()
        self.started: float | None = None
        self.first_token_at: float | None = None
        self.finished_at: float | None = None
        self.reused_tokens = 0
        self.spec: SpecStats | None = None
        self._events: "queue.Queue[Any]" = queue.Queue()
        self._cancel = threading.Event()
        self._done = threading.Event()

    # -------------------------------------------------------------- Steuerung
    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    # -------------------------------------------------------------- Ergebnisse
    def stream(self, timeout: float | None = None) -> Iterator[int]:
        """Token-IDs, sobald sie vorliegen (endet mit dem Auftrag)."""
        while True:
            try:
                item = self._events.get(timeout=timeout)
            except queue.Empty:
                raise TimeoutError("Keine Ausgabe innerhalb des Zeitlimits.") from None
            if item is _END:
                return
            yield item

    def result(self, timeout: float | None = None) -> list[int]:
        if not self._done.wait(timeout):
            raise TimeoutError("Der Auftrag ist nicht rechtzeitig fertig geworden.")
        if self.status == "fehler":
            raise RuntimeError(self.error or "Generierung fehlgeschlagen")
        return list(self.tokens)

    @property
    def ttft(self) -> float | None:
        """Zeit bis zum ersten Token (Sekunden, ab Start der Bearbeitung)."""
        return None if self.first_token_at is None or self.started is None else self.first_token_at - self.started

    @property
    def queue_time(self) -> float | None:
        return None if self.started is None else self.started - self.created

    @property
    def tokens_per_second(self) -> float | None:
        if self.first_token_at is None or self.finished_at is None or len(self.tokens) < 2:
            return None
        span = self.finished_at - self.first_token_at
        return (len(self.tokens) - 1) / span if span > 0 else None

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "status": self.status, "ende": self.finish_reason, "tokens": len(self.tokens),
                "ttft_s": self.ttft, "tokens_pro_s": self.tokens_per_second, "wartezeit_s": self.queue_time,
                "praefix_wiederverwendet": self.reused_tokens,
                "entwurf_angenommen": None if self.spec is None else round(self.spec.acceptance_rate, 3)}


class InferenceEngine:
    """Bedient Generierungs-Anfragen nacheinander in einem Arbeitsfaden (siehe Modul-Doku)."""

    def __init__(self, model: torch.nn.Module, max_queue: int = 16, prefix_cache: PrefixCache | None = None,
                 draft: torch.nn.Module | None = None, speculative_k: int = 4):
        if not hasattr(model, "generate_stream"):
            raise TypeError("Die Engine braucht ein Modell mit generate_stream (decoder_only-Transformer).")
        self.model, self.draft, self.speculative_k = model, draft, speculative_k
        self.prefix_cache = prefix_cache
        self._queue: "queue.Queue[Job | None]" = queue.Queue(maxsize=max_queue)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.completed = 0
        self.failed = 0
        self.tokens_total = 0

    # -------------------------------------------------------------- Lebenslauf
    def start(self) -> "InferenceEngine":
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="ki-inference", daemon=True)
                self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            thread, self._thread = self._thread, None
        if thread is not None:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            thread.join(timeout)

    def __enter__(self) -> "InferenceEngine":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    def submit(self, request: GenerationRequest) -> Job:
        self.start()
        job = Job(request)
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            raise EngineBusy(f"Warteschlange voll ({self._queue.maxsize} Aufträge) – später erneut versuchen.") from None
        return job

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {"wartend": self.pending, "fertig": self.completed, "fehlgeschlagen": self.failed,
                               "tokens": self.tokens_total}
        if self.prefix_cache is not None:
            ps = self.prefix_cache.stats
            out["praefix_cache"] = {"treffer": ps.hits, "anfragen": ps.lookups, "wiederverwendet": ps.tokens_reused,
                                    "bytes": self.prefix_cache.nbytes, "eintraege": len(self.prefix_cache)}
        return out

    # -------------------------------------------------------------- Arbeitsfaden
    def _loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            if job.cancelled:
                self._finish(job, "abgebrochen", "abgebrochen")
                continue
            try:
                self._run(job)
            except Exception as exc:  # noqa: BLE001 - ein fehlerhafter Auftrag darf die Engine nicht beenden
                job.error = f"{type(exc).__name__}: {exc}"
                self.failed += 1
                self._finish(job, "fehler", "fehler")

    def _finish(self, job: Job, status: str, reason: str) -> None:
        job.status, job.finish_reason, job.finished_at = status, reason, time.monotonic()
        job._events.put(_END)
        job._done.set()

    def _source(self, job: Job) -> Iterator[int]:
        """Token-IDs des Auftrags (normal, mit Präfix-Cache oder spekulativ)."""
        req, model = job.request, self.model
        device = next(model.parameters()).device
        ids = torch.tensor([req.prompt_ids], device=device)
        g = req.generation
        if req.speculative != "aus" and g.num_beams == 1:
            draft = self.draft if req.speculative == "entwurf" else None
            if req.speculative == "entwurf" and draft is None:
                raise ValueError("speculative='entwurf' braucht ein Entwurfsmodell (draft).")
            job.spec = SpecStats()
            for fresh in speculative_stream(model, ids, draft, self.speculative_k, g, stats=job.spec):
                yield from fresh
            return
        if g.num_beams > 1:
            out = model.generate(ids, g)[0, ids.shape[1]:].tolist()
            yield from out
            return
        if self.prefix_cache is not None and req.use_prefix_cache and model.supports_cache():
            cache, logits, job.reused_tokens = self.prefix_cache.prefill(model, req.prompt_ids, g.cache, device)
            stream = model.generate_stream(ids, g, prefilled=(cache, logits))
        else:
            stream = model.generate_stream(ids, g)
        for nxt in stream:
            yield int(nxt[0, 0])

    def _run(self, job: Job) -> None:
        req = job.request
        job.status, job.started = "läuft", time.monotonic()
        g = req.generation
        stops = set(([g.eos_token_id] if g.eos_token_id is not None else []) + list(g.stop_token_ids))
        seqs = [tuple(s) for s in req.stop_sequences if s]
        hold = max((len(s) for s in seqs), default=1) - 1
        pending: list[int] = []
        reason = "length"

        def emit(tokens: list[int]) -> None:
            for t in tokens:
                if job.first_token_at is None:
                    job.first_token_at = time.monotonic()
                job.tokens.append(t)
                job._events.put(t)

        source = self._source(job)
        try:
            for tok in source:
                if job.cancelled:
                    reason = "abgebrochen"
                    break
                if req.max_seconds is not None and time.monotonic() - job.started > req.max_seconds:
                    reason = "zeit"
                    break
                if tok in stops:
                    reason = "stop"
                    break
                pending.append(tok)
                hit = next((s for s in seqs if len(pending) >= len(s) and tuple(pending[-len(s):]) == s), None)
                if hit is not None:
                    del pending[-len(hit):]
                    reason = "stop"
                    break
                if len(pending) > hold:                       # sicher: kann kein Anfang einer Stopp-Folge mehr sein
                    emit(pending[:len(pending) - hold])
                    del pending[:len(pending) - hold]
        finally:
            close = getattr(source, "close", None)
            if close is not None:
                close()
        emit(pending)
        self.completed += 1
        self.tokens_total += len(job.tokens)
        self._finish(job, "abgebrochen" if reason == "abgebrochen" else "fertig", reason)


__all__ = ["InferenceEngine", "GenerationRequest", "Job", "EngineBusy"]
