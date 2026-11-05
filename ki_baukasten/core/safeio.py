"""
ki_baukasten.core.safeio
========================

**Sicheres Schreiben und Laden** von Dateien.

* ``atomic_save`` / ``atomic_write_text``: erst in eine temporäre Datei im selben Ordner schreiben, auf die
  Platte zwingen (``fsync``) und dann in einem Schritt austauschen (``os.replace``). Ein Absturz mitten im
  Schreiben hinterlässt so nie eine halbe Datei – die vorherige Version bleibt intakt. Die SHA-256-Prüfsumme
  entsteht beim Schreiben mit.
* ``safe_load``: ``torch.load`` mit ``weights_only=True`` – eine fremde Datei kann beim Laden keinen Code
  ausführen. Wer einer Datei ausdrücklich vertraut, gibt ``allow_pickle=True`` an.
* **Manifest** (``manifest.json`` im Checkpoint-Ordner): welche Datei zu welchem Schritt gehört, mit Prüfsumme
  und Typkennung – die automatische Wiederaufnahme nimmt so nur gültige, vollständige Stände.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


MANIFEST = "manifest.json"


class _HashingWriter:
    """Leitet Schreibzugriffe an eine Datei weiter und berechnet dabei die Prüfsumme."""

    def __init__(self, f: Any, digest: Any):
        self.f, self.digest = f, digest

    def write(self, data: bytes) -> int:
        self.digest.update(data)
        return self.f.write(data)

    def flush(self) -> None:
        self.f.flush()


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:                         # z. B. Windows: Ordner lassen sich nicht öffnen
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic(path: str | Path, write: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    digest = hashlib.sha256()
    try:
        with open(tmp, "wb") as f:
            write(_HashingWriter(f, digest))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def estimate_bytes(obj: Any, _seen: set[int] | None = None) -> int:
    """Grobe Größe in Bytes, die ``torch.save(obj)`` braucht (Summe aller Tensoren; Rest zählt als 1 KB)."""
    import torch

    _seen = set() if _seen is None else _seen
    if isinstance(obj, torch.Tensor):
        try:
            key = obj.untyped_storage().data_ptr()
            if key in _seen:
                return 0
            _seen.add(key)
            return obj.untyped_storage().nbytes()
        except (RuntimeError, NotImplementedError):
            return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(estimate_bytes(v, _seen) for v in obj.values()) + 1024
    if isinstance(obj, (list, tuple)):
        return sum(estimate_bytes(v, _seen) for v in obj) + 64
    return 64


def ensure_space(path: str | Path, needed: int, margin: float = 0.05) -> None:
    """Bricht **vor** dem Schreiben mit klarer Meldung ab, wenn auf dem Datenträger zu wenig Platz ist.

    Ohne diese Prüfung scheitert das Speichern erst nach Minuten mit ``OSError: No space left`` – und hinterlässt
    eine halbe Datei. Atomares Schreiben benötigt kurzzeitig den vollen Platz zusätzlich zur alten Datei."""
    import shutil

    target = Path(path)
    probe = target.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        return                                  # nicht ermittelbar → nicht blockieren
    need = int(needed * (1 + margin)) + (1 << 20)
    if free < need:
        raise OSError(f"Zu wenig Speicherplatz für '{target.name}': benötigt ca. {need / 2**20:.0f} MB, frei sind "
                      f"{free / 2**20:.0f} MB auf '{probe}'. Platz schaffen oder einen anderen Ordner wählen.")


def atomic_save(obj: Any, path: str | Path) -> str:
    """``torch.save`` atomar → SHA-256 der geschriebenen Datei. Prüft vorher den freien Platz."""
    import torch

    ensure_space(path, estimate_bytes(obj))
    return _atomic(path, lambda w: torch.save(obj, w))


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> str:
    """Textdatei atomar schreiben → SHA-256."""
    data = text.encode(encoding)
    return _atomic(path, lambda w: w.write(data))


def atomic_write_bytes(path: str | Path, data: bytes) -> str:
    """Binärdatei atomar schreiben (prüft vorher den freien Platz) → SHA-256."""
    ensure_space(path, len(data))
    return _atomic(path, lambda w: w.write(data))


def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


class UnsafeFileError(RuntimeError):
    """Die Datei enthält Python-Objekte, deren Laden Code ausführen könnte."""


def safe_load(path: str | Path, map_location: Any = None, allow_pickle: bool = False, what: str = "Datei") -> Any:
    """``torch.load`` ohne Codeausführung (``weights_only=True``).

    Enthält die Datei beliebige Python-Objekte, wird sie nur mit ``allow_pickle=True`` geladen – das ist eine
    ausdrückliche Vertrauenserklärung für genau diese Datei.
    """
    import torch

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:  # noqa: BLE001 - UnpicklingError, RuntimeError je nach Torch-Version
        if not _pickle_error(exc):
            raise
        if not allow_pickle:
            raise UnsafeFileError(
                f"{what} '{path}' enthält Python-Objekte, deren Laden Code ausführen könnte – abgelehnt. Nur wenn "
                f"Sie der Datei vertrauen: mit allow_pickle=True laden. ({type(exc).__name__}: {str(exc)[:160]})"
            ) from exc
        import warnings

        warnings.warn(f"{what} '{path}' wird mit allow_pickle=True geladen (vertrauenswürdige Quelle).", stacklevel=2)
        return torch.load(path, map_location=map_location, weights_only=False)


def _pickle_error(exc: BaseException) -> bool:
    import pickle

    text = str(exc)
    return isinstance(exc, pickle.UnpicklingError) or "weights_only" in text or "Unsupported global" in text


# ---------------------------------------------------------------------------- Manifest
def read_manifest(directory: str | Path) -> dict[str, Any]:
    path = Path(directory) / MANIFEST
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and isinstance(data.get("entries"), list) else {"entries": []}
    except (OSError, ValueError):
        return {"entries": []}


def register(path: str | Path, sha256: str, **meta: Any) -> None:
    """Datei im Manifest ihres Ordners eintragen (ersetzt einen alten Eintrag gleichen Namens)."""
    path = Path(path)
    manifest = read_manifest(path.parent)
    entries = [e for e in manifest["entries"] if e.get("file") != path.name]
    entries.append({"file": path.name, "sha256": sha256, "time": time.time(), **meta})
    manifest = {"format": 1, "entries": entries}
    atomic_write_text(path.parent / MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=1, default=str))


def unregister(path: str | Path) -> None:
    path = Path(path)
    manifest = read_manifest(path.parent)
    entries = [e for e in manifest["entries"] if e.get("file") != path.name]
    if len(entries) != len(manifest["entries"]):
        atomic_write_text(path.parent / MANIFEST, json.dumps({"format": 1, "entries": entries}, ensure_ascii=False,
                                                              indent=1, default=str))


def valid_entries(directory: str | Path, kind: str | None = None) -> list[tuple[Path, dict]]:
    """Gültige Einträge (Datei vorhanden, Prüfsumme stimmt), neuester Trainingsstand zuerst."""
    directory = Path(directory)
    out = []
    for e in read_manifest(directory)["entries"]:
        f = directory / str(e.get("file", ""))
        if kind is not None and e.get("kind") != kind:
            continue
        if f.is_file() and sha256_file(f) == e.get("sha256"):
            out.append((f, e))
    out.sort(key=lambda fe: (fe[1].get("step", -1), fe[1].get("time", 0)), reverse=True)
    return out
