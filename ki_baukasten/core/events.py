"""
ki_baukasten.core.events
========================

**Ereignisbus**: Training, Suche, Ablauf und Export melden, was sie tun – wer sich dafür interessiert, hört zu
(Oberflächen, Dashboards, eigene Auswertungen), ohne dass der Baukasten sie kennen muss.

::

    from ki_baukasten.core.events import events, JsonlSink

    events.subscribe("training.*", lambda e: print(e["thema"], e.get("schritt")))
    events.subscribe("*", JsonlSink("ereignisse.jsonl"))          # alles protokollieren
    projekt.train()                                               # → training.start, training.metriken …, training.ende

Themen sind Punkt-getrennt (``training.metriken``); ``"training.*"`` passt auf alles darunter, ``"*"`` auf alles.
Hörer laufen im Thread des Absenders; ein fehlerhafter Hörer wird gemeldet (Warnung), stört aber nie das Training.
"""

from __future__ import annotations

import json
import threading
import time
import warnings
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Callable


class EventBus:
    def __init__(self) -> None:
        self._subs: list[tuple[str, Callable[[dict[str, Any]], Any]]] = []
        self._files: set[str] = set()
        self._lock = threading.RLock()

    def subscribe(self, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> Callable[[], None]:
        """Hörer anmelden → Funktion zum Abmelden. ``pattern``: ``"*"``, ``"training.*"`` oder genaues Thema."""
        with self._lock:
            self._subs.append((pattern, handler))

        def unsubscribe() -> None:
            with self._lock:
                try:
                    self._subs.remove((pattern, handler))
                except ValueError:
                    pass
        return unsubscribe

    def publish(self, topic: str, **payload: Any) -> dict[str, Any]:
        event = {"thema": topic, "zeit": time.time(), **payload}
        with self._lock:
            targets = [h for pattern, h in self._subs if pattern == "*" or fnmatchcase(topic, pattern)]
        for handler in targets:
            try:
                handler(event)
            except Exception as exc:  # noqa: BLE001 - ein Hörer darf nie das Training stoppen
                warnings.warn(f"Ereignis-Hörer {getattr(handler, '__name__', handler)!r} ist bei '{topic}' ausgefallen: {exc}")
        return event

    def attach_file(self, path: str | Path) -> bool:
        """Alle Ereignisse in eine JSONL-Datei schreiben – höchstens einmal je Datei (→ ``True``, wenn neu angehängt)."""
        key = str(Path(path).resolve())
        with self._lock:
            if key in self._files:
                return False
            self._files.add(key)
        self.subscribe("*", JsonlSink(path))
        return True

    def clear(self) -> None:
        with self._lock:
            self._subs.clear()
            self._files.clear()

    def __len__(self) -> int:
        return len(self._subs)


class JsonlSink:
    """Hörer, der jedes Ereignis als JSON-Zeile schreibt (anhängend, sofort auf die Platte)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def __call__(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=False, default=str)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


#: Gemeinsamer Bus des Prozesses (``Project.events`` zeigt darauf).
events = EventBus()

__all__ = ["EventBus", "JsonlSink", "events"]
