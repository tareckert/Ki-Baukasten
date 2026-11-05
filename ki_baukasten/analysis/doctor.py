"""
ki_baukasten.analysis.doctor
============================

**Selbstdiagnose** (``python -m ki_baukasten doctor``): Ist die Installation vollständig, ist der Rechner für den
Baukasten gut eingestellt, und läuft ein kleines Training wirklich durch?

Geprüft wird (jeweils ✓ ok · ⚠ Hinweis/Warnung · ✗ Fehler · ℹ Information):

* Python- und PyTorch-Version, Rechengerät, Kerne, Befehlssätze, RAM, freier Plattenplatz;
* optionale Pakete (NumPy, YAML, safetensors, transformers, ONNX …) – fehlende sind kein Fehler, schalten nur
  einzelne Funktionen ab;
* Offline-Modus, Netzwerksperre, Umgebungsvariablen;
* Schreibrechte in Arbeits-, Zwischenspeicher- und Temp-Ordner;
* Registries (alle Bausteine importierbar, keine doppelten Namen);
* Modellordner (``runtime.models_dir``) mit Vollständigkeitsprüfung;
* ein Selbsttest: kleines Netz bauen, 20 Schritte trainieren, speichern und wieder laden (Sekunden).
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import platform
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ICON = {"ok": "✓", "warnung": "⚠", "fehler": "✗", "info": "ℹ"}


@dataclass
class Finding:
    group: str
    name: str
    status: str                 # ok | warnung | fehler | info
    detail: str = ""
    hint: str = ""

    def __str__(self) -> str:
        tail = f"  → {self.hint}" if self.hint else ""
        return f"  {_ICON[self.status]} {self.name}: {self.detail}{tail}"


OPTIONAL = {
    "numpy": ("Daten aus CSV/Tabellen, viele Auswertungen", "pip install numpy"),
    "yaml": ("Konfigurationen als YAML", "pip install pyyaml"),
    "safetensors": ("schnelleres safetensors-Laden (eigener Leser ist eingebaut)", "pip install safetensors"),
    "transformers": ("Hugging-Face-Modelle importieren", "pip install transformers"),
    "onnx": ("ONNX-Export", "pip install onnx"),
    "matplotlib": ("Diagramme in Berichten", "pip install matplotlib"),
    "tensorboard": ("TensorBoard-Protokollierung", "pip install tensorboard"),
    "wandb": ("Weights-&-Biases-Protokollierung (offline nutzbar)", "pip install wandb"),
    "mlflow": ("MLflow-Protokollierung (lokal nutzbar)", "pip install mlflow"),
    "torchao": ("zusätzliche Quantisierungs-Kerne", "pip install torchao"),
    "playwright": ("Browser-Tests des Editors", "pip install playwright"),
}


def _have(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def run_doctor(path: str | Path = ".", selftest: bool = True, models_dir: str | None = None) -> list[Finding]:
    """Führt alle Prüfungen aus → Liste von :class:`Finding`."""
    out: list[Finding] = []
    add = lambda *a, **k: out.append(Finding(*a, **k))                        # noqa: E731
    path = Path(path)

    # ---------------------------------------------------------------- System
    from .. import __version__

    ver = sys.version_info
    add("System", "KI-Baukasten", "info", f"Version {__version__} · Python {ver.major}.{ver.minor}.{ver.micro} · "
        f"{platform.system()} {platform.machine()}")
    if ver < (3, 10):
        add("System", "Python", "fehler", f"{ver.major}.{ver.minor} ist zu alt", "Python 3.10 oder neuer installieren")
    torch = None
    if _have("torch"):
        import torch  # noqa: F811

        add("System", "PyTorch", "ok", f"{torch.__version__}"
            + (f" · CUDA {torch.version.cuda}" if torch.cuda.is_available() else " · ohne CUDA-GPU"))
        from ..memory.hardware import detect

        hw = detect(None, path)
        add("Hardware", "Gerät", "ok", hw.name + (f" · {hw.memory_gb:.1f} GB" if hw.memory_gb else ""))
        cores = f"{hw.physical_cores or hw.cpu_cores} Kerne" + (f" / {hw.cpu_cores} Threads" if hw.physical_cores and
                                                                hw.physical_cores != hw.cpu_cores else "")
        add("Hardware", "CPU", "ok" if hw.cpu_cores >= 2 else "warnung", cores + (
            ", Befehlssätze: " + ", ".join(f for f in hw.cpu_flags if f.startswith(("avx", "amx", "neon", "fma")))
            if hw.cpu_flags else ""))
        if hw.ram_available_gb is not None:
            low = hw.ram_available_gb < 2
            add("Hardware", "Arbeitsspeicher", "warnung" if low else "ok",
                f"{hw.ram_available_gb:.1f} GB frei von {hw.ram_gb or 0:.1f} GB",
                "weniger Programme offen halten oder memory.offload nutzen" if low else "")
        if hw.disk_free_gb is not None:
            low = hw.disk_free_gb < 2
            add("Hardware", "Plattenplatz", "warnung" if low else "ok", f"{hw.disk_free_gb:.1f} GB frei in '{path.resolve()}'",
                "Checkpoints und Exporte brauchen Platz – aufräumen" if low else "")
        phys = hw.physical_cores or hw.cpu_cores
        if hw.device == "cpu" and torch.get_num_threads() > phys:
            add("Hardware", "CPU-Threads", "warnung", f"PyTorch nutzt {torch.get_num_threads()} Threads bei {phys} echten Kernen",
                f"memory.cpu_threads = {phys}")
        if hw.device == "cuda" and hw.capability and hw.capability < (8, 0):
            add("Hardware", "Präzision", "info", f"{hw.name} (CC {hw.capability[0]}.{hw.capability[1]}): fp16 mit Loss-Scaling "
                "statt bf16 – der Baukasten wählt das automatisch.")
        elif hw.device == "cpu" and not torch.cuda.is_available():
            add("Hardware", "GPU", "info", "keine GPU erkannt – Training läuft auf der CPU (kleine/mittlere Modelle sind ok)")
    else:
        add("System", "PyTorch", "fehler", "nicht installiert", "pip install torch")

    # ---------------------------------------------------------------- Pakete
    missing = []
    for mod, (why, cmd) in OPTIONAL.items():
        if not _have(mod):
            missing.append((mod, why, cmd))
    present = [m for m in OPTIONAL if m not in {x[0] for x in missing}]
    add("Pakete", "vorhanden", "ok", ", ".join(present) or "keine optionalen Pakete")
    for mod, why, cmd in missing:
        add("Pakete", mod, "info", f"fehlt – {why}", cmd)

    # ---------------------------------------------------------------- Offline
    from ..core.offline import current_guard, is_offline

    add("Offline", "Modus", "ok" if is_offline() else "info",
        "offline (nichts wird nachgeladen oder gesendet)" if is_offline() else
        "dieser Prozess ist noch nicht im Offline-Modus – jedes Projekt schaltet ihn mit runtime.offline "
        "(Standard: an) ein")
    add("Offline", "Netzwerksperre", "info", current_guard())
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "WANDB_MODE"):
        if os.environ.get(var):
            add("Offline", var, "info", os.environ[var])

    # ---------------------------------------------------------------- Ordner
    from ..core.offline import cache_root

    for label, folder in (("Arbeitsordner", path), ("Zwischenspeicher", None), ("Temp", Path(tempfile.gettempdir()))):
        try:
            target = folder if folder is not None else cache_root()
            target = Path(target)
            target.mkdir(parents=True, exist_ok=True)
            probe = target / f".ki_doctor_{os.getpid()}"
            probe.write_text("ok")
            probe.unlink()
            add("Ordner", label, "ok", f"beschreibbar: {target.resolve()}")
        except OSError as exc:
            add("Ordner", label, "fehler", f"nicht beschreibbar ({exc})", "Rechte prüfen oder runtime.cache_dir ändern")

    # ---------------------------------------------------------------- Registries
    try:
        from ..core import registry as _reg
        from ..core.registry import all_registries

        regs = all_registries()
        total = sum(len(r) for r in regs.values())
        add("Bausteine", "Registries", "ok", f"{len(regs)} Registries, {total} Bausteine")
        _ = _reg
    except Exception as exc:  # noqa: BLE001
        add("Bausteine", "Registries", "fehler", f"{type(exc).__name__}: {exc}", "Installation prüfen")

    # ---------------------------------------------------------------- Modelle
    from ..core.catalog import scan_models

    folder = Path(models_dir or "modelle")
    if folder.exists():
        found = scan_models(folder)
        bad = [m for m in found if not m.complete]
        add("Modelle", f"Ordner '{folder}'", "warnung" if bad else "ok",
            f"{len(found)} Modell(e)" + (f", davon {len(bad)} unvollständig: " + ", ".join(m.name for m in bad) if bad else ""),
            "python -m ki_baukasten katalog " + str(folder) if bad else "")
    else:
        add("Modelle", f"Ordner '{folder}'", "info", "nicht vorhanden – optional (Ablage für importierte Modelle)")

    # ---------------------------------------------------------------- Selbsttest
    if selftest and torch is not None:
        out.extend(_selftest())
    return out


def _selftest() -> list[Finding]:
    try:
        from .. import Project
        from ..core.offline import current_guard, set_network_guard

        t0 = time.perf_counter()
        p = Project.from_preset("tabellen_klassifikation")
        p.set("training.epochs", 2)
        p.set("training.verbose", False)
        p.set("training.logging.backends", [])
        guard = current_guard()
        if guard == "aus":
            set_network_guard("lan")                      # der Selbsttest beweist: ohne Internet läuft alles
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p.train()
                target = p.save(Path(tmp) / "doctor")
                q = Project.load(target)
                pred = q.predict(q._ensure_model().example_input(2))
        finally:
            if guard == "aus":
                set_network_guard("aus")
        ok = pred is not None
        return [Finding("Selbsttest", "Bauen · Trainieren · Speichern · Laden", "ok" if ok else "fehler",
                        f"in {time.perf_counter() - t0:.1f} s" + (" (unter Netzwerksperre)" if guard == "aus" else ""))]
    except Exception as exc:  # noqa: BLE001
        return [Finding("Selbsttest", "Bauen · Trainieren · Speichern · Laden", "fehler", f"{type(exc).__name__}: {exc}",
                        "python -m ki_baukasten doctor --ohne-selbsttest zeigt den Rest; Fehler melden")]


def format_findings(findings: list[Finding]) -> str:
    lines: list[str] = []
    group = None
    for f in findings:
        if f.group != group:
            group = f.group
            lines.append(f"\n[{group}]")
        lines.append(str(f))
    n = {s: sum(1 for f in findings if f.status == s) for s in ("fehler", "warnung")}
    lines.append("")
    lines.append("Ergebnis: " + ("alles in Ordnung ✓" if not n["fehler"] and not n["warnung"] else
                                 f"{n['fehler']} Fehler, {n['warnung']} Hinweis(e)/Warnung(en)"))
    return "\n".join(lines).lstrip("\n")


def exit_code(findings: list[Finding]) -> int:
    return 1 if any(f.status == "fehler" for f in findings) else 0


__all__ = ["Finding", "run_doctor", "format_findings", "exit_code"]
_ = Any
