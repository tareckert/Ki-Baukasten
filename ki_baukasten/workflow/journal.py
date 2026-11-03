"""
ki_baukasten.workflow.journal
=============================

**Stufen-Journal des Ablaufs** (``Project.run``): Welche Stufe ist fertig? Nach einem Abbruch (Absturz, Zeitslot vorbei,
Strg+C) rechnet ein erneuter Aufruf nur noch den Rest – ein bereits trainiertes Modell wird aus seinem Zwischenstand
geladen statt neu trainiert.

Das Journal gilt nur für **dieselbe Konfiguration** (Hash über alle Einstellungen außer denen des Journals selbst): Wer
etwas ändert, bekommt einen frischen Lauf – nie ein Ergebnis, das zu anderen Einstellungen gehört.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


def config_hash(config: dict[str, Any]) -> str:
    """Hash der Konfiguration ohne ``workflow.journal``/``workflow.resume`` und ohne Laufzeit-/Ausgabeordner."""
    cfg = json.loads(json.dumps(config, default=str))
    wf = cfg.get("workflow", {})
    for key in ("journal", "resume"):
        wf.pop(key, None)
    cfg.pop("runtime", None)
    cfg.pop("output_dir", None)
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


class StageJournal:
    def __init__(self, path: str | Path, resume: bool, chash: str):
        self.path = Path(path)
        self.chash = chash
        self.done: dict[str, dict[str, Any]] = {}
        self.ignored = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            if resume:
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(rec, dict) or rec.get("art") != "stufe":
                        continue
                    if rec.get("hash") == chash and rec.get("status") == "fertig":
                        self.done[rec["name"]] = rec
                    else:
                        self.ignored += 1
            else:
                os.replace(self.path, self.path.with_name(self.path.name + ".alt"))
        self._write({"art": "lauf", "hash": chash, "zeit": time.strftime("%Y-%m-%dT%H:%M:%S")})

    def _write(self, rec: dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def has(self, name: str) -> bool:
        return name in self.done

    def checkpoint(self, name: str) -> str | None:
        return (self.done.get(name) or {}).get("zwischenstand")

    def result(self, name: str) -> Any:
        return (self.done.get(name) or {}).get("ergebnis")

    def record(self, name: str, seconds: float, result: Any = None, checkpoint: str | None = None, status: str = "fertig") -> None:
        self._write({"art": "stufe", "name": name, "hash": self.chash, "status": status, "sekunden": round(seconds, 3),
                     "ergebnis": result, "zwischenstand": checkpoint, "zeit": time.strftime("%Y-%m-%dT%H:%M:%S")})


__all__ = ["StageJournal", "config_hash"]
