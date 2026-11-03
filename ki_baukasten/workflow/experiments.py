"""
ki_baukasten.workflow.experiments
=================================

**Experiment-Verwaltung** mit SQLite (eine Datei, keine Zusatzpakete): jeder Lauf mit Konfiguration, Kennzeichen
(Tags), Metrik-Verlauf, Ergebnissen und Artefakten (Dateien samt Prüfsumme) – vergleichbar, abfragbar, nachvollziehbar.

::

    store = ExperimentStore("experimente.db")
    run = store.start_run("lr_test", config=projekt.config.to_dict(), tags=["tabelle"])
    store.log_metrics(run, step=10, values={"loss": 0.4}, phase="train")
    store.finish_run(run, "fertig", final={"val_accuracy": 0.93})
    store.best("val_accuracy", mode="max")            # → RunRecord
    print(store.compare(store.runs(tag="tabelle")))   # Tabelle: Lauf × Kennzahlen (+ was sich in der Konfiguration unterscheidet)

Als Logger-Ziel: ``training.logging.backends = ["console", {"name": "sqlite", "args": {"path": "experimente.db"}}]``
– jeder ``Project.train()`` landet dann automatisch in der Datenbank.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

_DDL = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, status TEXT NOT NULL, started REAL NOT NULL, finished REAL,
    tags TEXT NOT NULL DEFAULT '[]', config TEXT NOT NULL DEFAULT '{}', fingerprint TEXT, note TEXT, final TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS metrics (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, step INTEGER NOT NULL, phase TEXT NOT NULL,
    key TEXT NOT NULL, value REAL NOT NULL, t REAL NOT NULL);
CREATE INDEX IF NOT EXISTS metrics_run ON metrics(run_id, key, phase, step);
CREATE TABLE IF NOT EXISTS artifacts (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, kind TEXT NOT NULL, path TEXT NOT NULL,
    sha256 TEXT, bytes INTEGER, created REAL NOT NULL);
"""


@dataclass
class RunRecord:
    id: str
    name: str
    status: str
    started: float
    finished: float | None = None
    tags: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    fingerprint: str | None = None
    note: str | None = None
    final: dict[str, Any] = field(default_factory=dict)

    @property
    def seconds(self) -> float | None:
        return None if self.finished is None else self.finished - self.started

    def __str__(self) -> str:
        t = f"{self.seconds:.1f} s" if self.seconds is not None else "läuft"
        return f"{self.id[:8]}  {self.name:<24} {self.status:<10} {t:>9}  {', '.join(self.tags)}"


def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix] = d
    return out


class ExperimentStore:
    """Siehe Modul-Doku. Thread-sicher (eine Verbindung, durch ein Schloss geschützt)."""

    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, timeout=30.0)
        self._db.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    # ------------------------------------------------------------------ Schema
    def _migrate(self) -> None:
        with self._lock, self._db:
            self._db.executescript(_DDL)
            row = self._db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            version = int(row["value"]) if row else 0
            if version > SCHEMA_VERSION:
                raise RuntimeError(f"Die Datenbank '{self.path}' stammt von einer neueren Version des Baukastens "
                                   f"(Schema {version} > {SCHEMA_VERSION}). Bitte den Baukasten aktualisieren.")
            # künftige Schema-Änderungen: hier schrittweise von `version` auf SCHEMA_VERSION heben
            self._db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> "ExperimentStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------ Schreiben
    def start_run(self, name: str, config: dict[str, Any] | None = None, tags: list[str] | None = None,
                  fingerprint: str | None = None, note: str | None = None) -> str:
        run_id = uuid.uuid4().hex
        with self._lock, self._db:
            self._db.execute("INSERT INTO runs(id, name, status, started, tags, config, fingerprint, note) VALUES (?,?,?,?,?,?,?,?)",
                             (run_id, name, "läuft", time.time(), json.dumps(list(tags or []), ensure_ascii=False),
                              json.dumps(config or {}, ensure_ascii=False, default=str), fingerprint, note))
        return run_id

    def log_metrics(self, run_id: str, step: int, values: dict[str, float], phase: str = "train") -> None:
        now = time.time()
        rows = [(run_id, int(step), phase, str(k), float(v), now) for k, v in values.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))]
        if rows:
            with self._lock, self._db:
                self._db.executemany("INSERT INTO metrics(run_id, step, phase, key, value, t) VALUES (?,?,?,?,?,?)", rows)

    def finish_run(self, run_id: str, status: str = "fertig", final: dict[str, Any] | None = None) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE runs SET status=?, finished=?, final=? WHERE id=?",
                             (status, time.time(), json.dumps(final or {}, ensure_ascii=False, default=str), run_id))

    def add_artifact(self, run_id: str, kind: str, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        sha, size = None, None
        if p.is_file():
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for block in iter(lambda: f.read(1 << 22), b""):
                    h.update(block)
            sha, size = h.hexdigest(), p.stat().st_size
        with self._lock, self._db:
            self._db.execute("INSERT INTO artifacts(run_id, kind, path, sha256, bytes, created) VALUES (?,?,?,?,?,?)",
                             (run_id, kind, str(p), sha, size, time.time()))
        return {"kind": kind, "path": str(p), "sha256": sha, "bytes": size}

    def set_note(self, run_id: str, note: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE runs SET note=? WHERE id=?", (note, run_id))

    def tag(self, run_id: str, *tags: str) -> None:
        rec = self.get(run_id)
        merged = sorted(set(rec.tags) | set(tags))
        with self._lock, self._db:
            self._db.execute("UPDATE runs SET tags=? WHERE id=?", (json.dumps(merged, ensure_ascii=False), run_id))

    def delete(self, run_id: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM runs WHERE id=?", (run_id,))

    # ------------------------------------------------------------------ Lesen
    @staticmethod
    def _record(row: sqlite3.Row) -> RunRecord:
        return RunRecord(row["id"], row["name"], row["status"], row["started"], row["finished"], json.loads(row["tags"]),
                         json.loads(row["config"]), row["fingerprint"], row["note"], json.loads(row["final"]))

    def get(self, run_id: str) -> RunRecord:
        with self._lock:
            row = self._db.execute("SELECT * FROM runs WHERE id=? OR id LIKE ?", (run_id, run_id + "%")).fetchone()
        if row is None:
            raise KeyError(f"Lauf '{run_id}' nicht gefunden.")
        return self._record(row)

    def runs(self, status: str | None = None, tag: str | None = None, name: str | None = None,
             limit: int = 200) -> list[RunRecord]:
        sql, args = "SELECT * FROM runs WHERE 1=1", []
        if status:
            sql += " AND status=?"
            args.append(status)
        if name:
            sql += " AND name LIKE ?"
            args.append(name.replace("*", "%"))
        sql += " ORDER BY started DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        out = [self._record(r) for r in rows]
        return [r for r in out if tag in r.tags] if tag else out

    def series(self, run_id: str, key: str, phase: str | None = None) -> list[tuple[int, float]]:
        sql, args = "SELECT step, value FROM metrics WHERE run_id=? AND key=?", [self.get(run_id).id, key]
        if phase:
            sql += " AND phase=?"
            args.append(phase)
        with self._lock:
            return [(r["step"], r["value"]) for r in self._db.execute(sql + " ORDER BY step, rowid", args)]

    def metric_keys(self, run_id: str) -> list[str]:
        with self._lock:
            return [r["key"] for r in self._db.execute("SELECT DISTINCT key FROM metrics WHERE run_id=? ORDER BY key", (self.get(run_id).id,))]

    def last(self, run_id: str) -> dict[str, float]:
        """Letzter Wert jeder Kennzahl (bei mehreren Phasen mit gleichem Namen zählt die zuletzt geschriebene)."""
        rid = self.get(run_id).id
        with self._lock:
            rows = self._db.execute("SELECT key, value FROM metrics WHERE run_id=? ORDER BY rowid", (rid,)).fetchall()
        return {r["key"]: r["value"] for r in rows}

    def artifacts(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT kind, path, sha256, bytes, created FROM artifacts WHERE run_id=? ORDER BY created",
                                    (self.get(run_id).id,)).fetchall()
        return [dict(r) for r in rows]

    def verify_artifacts(self, run_id: str) -> dict[str, str]:
        """Prüft Dateien gegen die gespeicherte Prüfsumme → ``{pfad: ok | fehlt | geändert}``."""
        out = {}
        for a in self.artifacts(run_id):
            p = Path(a["path"])
            if not p.is_file():
                out[a["path"]] = "fehlt"
            else:
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for block in iter(lambda: f.read(1 << 22), b""):
                        h.update(block)
                out[a["path"]] = "ok" if h.hexdigest() == a["sha256"] else "geändert"
        return out

    # ------------------------------------------------------------------ Auswerten
    def best(self, key: str, mode: str = "min", reduce: str = "best", tag: str | None = None,
             phase: str | None = None) -> RunRecord | None:
        """Der Lauf mit dem besten Wert von ``key`` – ``reduce='best'`` (bester Wert im Verlauf) oder ``'last'``."""
        best_rec, best_val = None, None
        for rec in self.runs(tag=tag):
            vals = [v for _, v in self.series(rec.id, key, phase)]
            if not vals:
                continue
            v = (min(vals) if mode == "min" else max(vals)) if reduce == "best" else vals[-1]
            if best_val is None or (v < best_val if mode == "min" else v > best_val):
                best_rec, best_val = rec, v
        return best_rec

    @staticmethod
    def config_diff(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, Any, Any]]:
        fa, fb = _flatten(a), _flatten(b)
        return [(k, fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)]

    @staticmethod
    def _default_columns(lasts: list[dict[str, float]], limit: int = 8) -> list[str]:
        """Aussagekräftigste Kennzahlen zuerst: Validierung/Test, dann Verlust und Genauigkeit, dann der Rest – ohne
        Doppelungen (``ergebnis.x`` zeigt dasselbe wie ``x``, solange es ``x`` gibt)."""
        names = {k for d in lasts for k in d}

        def rank(key: str) -> tuple[int, bool, str]:
            base = key.removeprefix("ergebnis.")
            group = 0 if base.startswith(("val_", "test_")) else 1 if base in ("loss", "accuracy") else 2
            return group, key.startswith("ergebnis."), key

        cols: list[str] = []
        seen: set[str] = set()
        for key in sorted(names, key=rank):
            base = key.removeprefix("ergebnis.")
            if base not in seen:
                seen.add(base)
                cols.append(key)
        return cols[:limit]

    def compare(self, records: list[RunRecord], keys: list[str] | None = None) -> str:
        """Tabelle Lauf × Kennzahl (letzter Wert) plus die Konfigurationsunterschiede zum ersten Lauf."""
        if not records:
            return "(keine Läufe)"
        lasts = [self.last(r.id) | {f"ergebnis.{k}": v for k, v in r.final.items() if isinstance(v, (int, float))} for r in records]
        cols = keys or self._default_columns(lasts)
        head = ["Lauf", "Status", *cols]
        rows = [[r.name[:22], r.status, *[f"{d[c]:.4g}" if c in d else "–" for c in cols]] for r, d in zip(records, lasts)]
        widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
        lines = ["  ".join(str(x).ljust(w) for x, w in zip(row, widths)) for row in [head, *rows]]
        if len(records) > 1:
            lines.append("")
            lines.append(f"Unterschiede in der Konfiguration (zu '{records[0].name}'):")
            for other in records[1:]:
                diff = self.config_diff(records[0].config, other.config)
                shown = ", ".join(f"{k}: {a!r} → {b!r}" for k, a, b in diff[:6]) + (f" … (+{len(diff) - 6})" if len(diff) > 6 else "")
                lines.append(f"  {other.name}: {shown or 'keine'}")
        return "\n".join(lines)

    def export_json(self, path: str | Path) -> int:
        data = [{**rec.__dict__, "metriken": {k: self.series(rec.id, k) for k in self.metric_keys(rec.id)},
                 "artefakte": self.artifacts(rec.id)} for rec in self.runs(limit=10 ** 6)]
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        return len(data)


__all__ = ["ExperimentStore", "RunRecord", "SCHEMA_VERSION"]
