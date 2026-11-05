"""
ki_baukasten.analysis.compat
============================

**Kompatibilitäts-Engine** – prüft die Einstellungen eines Projekts gegen die *tatsächliche* Hardware und gegen
sich selbst: Was läuft hier nur emuliert (langsam), was bewirkt nichts, was widerspricht sich, was braucht Netzwerk?

Jede Regel nennt Schweregrad, betroffene Einstellung, Begründung und – wo eindeutig – eine Korrektur, die
``apply_fixes`` bzw. ``Project.compat(apply=True)`` direkt übernimmt::

    for issue in p.compat():
        print(issue)     # ⚠ memory.mixed_precision = 'bf16': Turing-GPU ohne bf16 … → memory.mixed_precision = 'fp16'

======  ==============================================================================================
Grad    Bedeutung
======  ==============================================================================================
fehler  läuft so nicht (oder führt garantiert zu falschen Ergebnissen)
warnung läuft, aber langsam, wirkungslos oder riskant
hinweis gut zu wissen
======  ==============================================================================================
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable

from ..core.config import BaseConfig, safe_get

SEVERITIES = ("fehler", "warnung", "hinweis")
_ICON = {"fehler": "✗", "warnung": "⚠", "hinweis": "ℹ"}


@dataclass(frozen=True)
class CompatIssue:
    id: str
    severity: str
    path: str
    message: str
    fix: str = ""
    auto_fix: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        tail = f" → {self.fix}" if self.fix else ""
        return f"{_ICON[self.severity]} {self.path}: {self.message}{tail}"


@dataclass
class Context:
    cfg: BaseConfig
    hw: Any                                  # HardwareInfo
    n_params: int | None = None
    paths: dict[str, Any] = field(default_factory=dict)

    def get(self, path: str, default: Any = None) -> Any:
        if path not in self.paths:
            self.paths[path] = safe_get(self.cfg, path, default)
        return self.paths[path]

    @property
    def cuda(self) -> bool:
        return self.hw.device == "cuda"

    @property
    def cpu(self) -> bool:
        return self.hw.device == "cpu"

    @property
    def cc(self) -> tuple[int, int]:
        return self.hw.capability or (0, 0)


Check = Callable[[Context], "CompatIssue | list[CompatIssue] | None"]
_RULES: list[Check] = []


def rule(fn: Check) -> Check:
    _RULES.append(fn)
    return fn


def _i(rule_id: str, sev: str, path: str, msg: str, fix: str = "", auto: dict[str, Any] | None = None) -> CompatIssue:
    return CompatIssue(rule_id, sev, path, msg, fix, auto or {})


# ---------------------------------------------------------------------------------------------- Präzision
@rule
def _bf16_unsupported(c: Context):
    out = []
    for path in ("memory.mixed_precision", "memory.param_dtype"):
        v = c.get(path)
        if v in ("bf16", "bfloat16"):
            if c.cuda and c.cc < (8, 0):
                out.append(_i("bf16-gpu", "warnung", path,
                              f"{c.hw.name} (Compute Capability {c.cc[0]}.{c.cc[1]}) hat keine bf16-Tensor-Cores – "
                              "bf16 wird nur emuliert und ist deutlich langsamer.",
                              "fp16 (mit Loss-Scaling) bzw. 'auto'",
                              {path: "fp16" if path.endswith("mixed_precision") else "float16"}
                              if path.endswith("mixed_precision") else {path: "float32"}))
            elif c.cpu and not (c.hw.has("avx512_bf16") or c.hw.has("amx_bf16")):
                out.append(_i("bf16-cpu", "warnung", path,
                              "Diese CPU hat keine bf16-Befehle (AVX512-BF16/AMX) – bf16 läuft emuliert und langsam.",
                              "'none' (volle Genauigkeit) nutzen", {path: "none"} if path.endswith("precision") else {}))
    return out


@rule
def _fp16_on_cpu(c: Context):
    if c.get("memory.mixed_precision") == "fp16" and not c.cuda:
        return _i("fp16-cpu", "warnung", "memory.mixed_precision",
                  "fp16-Rechnung gibt es praktisch nur auf NVIDIA-GPUs; auf CPU/MPS ist sie langsam oder instabil.",
                  "'bf16' (falls unterstützt) oder 'none'", {"memory.mixed_precision": "auto"})


@rule
def _pure_fp16(c: Context):
    if c.get("memory.param_dtype") == "float16":
        return _i("fp16-rein", "warnung", "memory.param_dtype",
                  "Reines fp16-Training ohne float32-Hauptgewichte ist instabil (Unterläufe, Gewichte ändern sich nicht).",
                  "param_dtype 'bfloat16' (Ampere+) oder float32 mit memory.mixed_precision = 'fp16'")


@rule
def _fp16_no_scaler(c: Context):
    if c.get("memory.grad_scaler") in ("off", "aus", False) and c.get("memory.mixed_precision") == "fp16":
        return _i("fp16-scaler", "fehler", "memory.grad_scaler",
                  "fp16 ohne Loss-Scaling lässt kleine Gradienten verschwinden (Training stagniert oder wird NaN).",
                  "memory.grad_scaler = 'auto'", {"memory.grad_scaler": "auto"})


@rule
def _tf32_on_old_gpu(c: Context):
    if c.get("memory.matmul_precision") in ("high", "medium") and not (c.cuda and c.cc >= (8, 0)):
        return _i("tf32-alt", "hinweis", "memory.matmul_precision",
                  "TF32 gibt es erst ab NVIDIA Ampere – auf diesem Gerät hat die Einstellung keine Wirkung.",
                  "'auto' lassen", {"memory.matmul_precision": "auto"})


# ---------------------------------------------------------------------------------------------- Gerät-Wirkung
@rule
def _gpu_only_on_cpu(c: Context):
    out = []
    if not c.cuda:
        for path, off in (("memory.cudnn_benchmark", None), ("memory.channels_last", None),
                          ("memory.max_memory_fraction", None), ("memory.empty_cache_every_n_steps", None)):
            if c.get(path) not in (None, False):
                out.append(_i("nur-gpu", "hinweis", path, f"wirkt nur auf NVIDIA-GPUs (hier: {c.hw.device}).",
                              "zurücksetzen", {path: off}))
        if c.get("training.pin_memory") is True:
            out.append(_i("pin-cpu", "hinweis", "training.pin_memory", "bringt nur Vorteile bei Übertragung zur GPU.",
                          "None (automatisch)", {"training.pin_memory": None}))
    return out


@rule
def _threads(c: Context):
    out = []
    threads = c.get("memory.cpu_threads")
    cores = c.hw.physical_cores or c.hw.cpu_cores
    if threads and threads > c.hw.cpu_cores:
        out.append(_i("threads-viel", "warnung", "memory.cpu_threads",
                      f"{threads} Threads auf {c.hw.cpu_cores} logischen CPUs – Überbuchung bremst die Rechnung.",
                      f"höchstens {cores}", {"memory.cpu_threads": cores}))
    workers = c.get("training.num_workers", 0) or 0
    if workers and workers + (threads or cores) > c.hw.cpu_cores * 2:
        out.append(_i("worker-viel", "warnung", "training.num_workers",
                      f"{workers} Datenlader-Prozesse plus {threads or cores} Rechen-Threads übersteigen die {c.hw.cpu_cores} "
                      "CPUs deutlich.", f"num_workers ≤ {max(0, c.hw.cpu_cores - cores)}"))
    if workers and os.name == "nt":
        out.append(_i("worker-win", "hinweis", "training.num_workers",
                      "Unter Windows starten Datenlader-Prozesse neu (spawn) – bei kleinen Datensätzen oft langsamer.",
                      "num_workers = 0 ausprobieren"))
    return out


# ---------------------------------------------------------------------------------------------- Speicher/Quantisierung
_QUANT = ("int8", "int4", "nf4", "pal4")


@rule
def _quant_without_lora(c: Context):
    q = c.get("memory.quantization")
    if q in _QUANT and not c.get("memory.lora.enabled") and (c.get("training.epochs", 1) or c.get("training.max_steps")):
        return _i("quant-ohne-lora", "hinweis", "memory.quantization",
                  f"Quantisierte Gewichte ({q}) sind eingefroren – ohne LoRA trainieren nur Biases, Normen und Embeddings.",
                  "memory.lora.enabled = True (QLoRA) für Feintuning", {"memory.lora.enabled": True})


@rule
def _compile_conflicts(c: Context):
    if c.get("memory.compile") and (c.get("memory.offload.mode") in ("stream", "split") or c.get("memory.activation_offload")):
        return _i("compile-offload", "warnung", "memory.compile",
                  "torch.compile und das Auslagern von Blöcken/Aktivierungen (Hooks) vertragen sich schlecht – "
                  "Neu-Kompilierung bei jedem Schritt oder Fehler.", "memory.compile = False",
                  {"memory.compile": False})


@rule
def _checkpointing_and_stream(c: Context):
    if c.get("memory.gradient_checkpointing") and c.get("memory.offload.mode") == "stream":
        return _i("ckpt-stream", "hinweis", "memory.gradient_checkpointing",
                  "Block-Streaming rechnet jeden Block ohnehin einzeln – zusätzliches Checkpointing kostet nur Zeit.",
                  "eines von beiden")


@rule
def _offload_on_cpu(c: Context):
    if c.cpu and (c.get("memory.offload.mode") not in (None, "none") or c.get("memory.activation_offload")):
        return _i("offload-cpu", "hinweis", "memory.offload.mode",
                  "Auslagern in den RAM bringt auf einer reinen CPU-Rechnung nichts (alles liegt schon im RAM).",
                  "'none'", {"memory.offload.mode": "none", "memory.activation_offload": False})


@rule
def _distributed(c: Context):
    out = []
    strat = c.get("training.distributed.strategy", "none")
    if strat not in (None, "none"):
        backend = c.get("training.distributed.backend", "auto")
        if not c.cuda and backend == "nccl":
            out.append(_i("nccl-cpu", "fehler", "training.distributed.backend", "NCCL gibt es nur für NVIDIA-GPUs.",
                          "'gloo' bzw. 'auto'", {"training.distributed.backend": "auto"}))
        if strat == "fsdp" and not c.cuda:
            out.append(_i("fsdp-cpu", "warnung", "training.distributed.strategy",
                          "FSDP ist für GPUs gebaut; auf CPU ist 'ddp' einfacher und schneller.", "'ddp'",
                          {"training.distributed.strategy": "ddp"}))
    return out


# ---------------------------------------------------------------------------------------------- Offline / Vertrauen
@rule
def _hf_online(c: Context):
    if c.get("model.format") == "huggingface" and c.get("runtime.offline", True):
        from pathlib import Path

        p = c.get("model.path", "")
        if p and not Path(str(p)).is_dir():
            return _i("hf-offline", "fehler", "model.path",
                      f"'{p}' ist kein lokaler Ordner – das Laden bräuchte das Netz, aber runtime.offline ist an.",
                      "Modell vorher in einen lokalen Ordner laden (runtime.models_dir) oder `with allow_network():`")


@rule
def _remote_code(c: Context):
    if c.get("model.trust_remote_code") or c.get("runtime.trust_remote_code"):
        return _i("remote-code", "hinweis", "model.trust_remote_code",
                  "Python-Code aus dem Modellordner wird ausgeführt – nur bei vertrauenswürdiger Quelle.")


@rule
def _online_logger(c: Context):
    if not c.get("runtime.offline", True):
        return None
    out = []
    for b in c.get("training.logging.backends", []) or []:
        name = (b.get("name") if isinstance(b, dict) else str(b)) or ""
        if name in ("wandb", "mlflow", "comet", "neptune"):
            out.append(_i("logger-offline", "hinweis", "training.logging.backends",
                          f"'{name}' läuft im Offline-Modus lokal (Läufe liegen als Dateien und lassen sich später "
                          "hochladen).", ""))
    return out


@rule
def _guard_vs_distributed(c: Context):
    if c.get("runtime.network_guard") == "lokal" and c.get("training.distributed.strategy", "none") not in (None, "none"):
        return _i("guard-verteilt", "warnung", "runtime.network_guard",
                  "Die Sperre 'lokal' blockiert Verbindungen zu anderen Rechnern – verteiltes Training über mehrere "
                  "Rechner geht nur mit 'lan'.", "'lan'", {"runtime.network_guard": "lan"})


# ---------------------------------------------------------------------------------------------- Platz
@rule
def _disk(c: Context):
    if c.n_params and c.hw.disk_free_gb is not None:
        need = c.n_params * 4 * 4 / 2 ** 30                     # Gewichte + Adam-Zustände + EMA grob
        if c.hw.disk_free_gb < need * 1.2:
            return _i("platte", "warnung", "training.logging.directory",
                      f"Ein vollständiger Checkpoint braucht etwa {need:.1f} GB, frei sind {c.hw.disk_free_gb:.1f} GB.",
                      "Platz schaffen oder Checkpoint-Anzahl senken")


def check_compat(cfg: BaseConfig, hardware: Any = None, n_params: int | None = None) -> list[CompatIssue]:
    """Prüft ``cfg`` gegen ``hardware`` (Standard: das Gerät laut ``memory.device``)."""
    if hardware is None:
        from ..memory.hardware import detect

        try:
            hardware = detect(safe_get(cfg, "memory.device", "auto") if safe_get(cfg, "memory.device", "auto") != "auto" else None)
        except Exception:  # noqa: BLE001 - unbekanntes Gerät
            hardware = detect("cpu")
    ctx = Context(cfg, hardware, n_params)
    out: list[CompatIssue] = []
    for fn in _RULES:
        try:
            res = fn(ctx)
        except Exception:  # noqa: BLE001 - eine defekte Regel darf die anderen nicht verhindern
            continue
        if res:
            out.extend(res if isinstance(res, list) else [res])
    order = {s: i for i, s in enumerate(SEVERITIES)}
    return sorted(out, key=lambda i: (order[i.severity], i.path))


def apply_fixes(project: Any, issues: list[CompatIssue] | None = None, severities: tuple[str, ...] = ("fehler", "warnung")
                ) -> list[str]:
    """Wendet die eindeutigen Korrekturen an → Liste der Änderungen."""
    issues = issues if issues is not None else check_compat(project.config)
    done: list[str] = []
    for issue in issues:
        if issue.severity in severities and issue.auto_fix:
            for path, value in issue.auto_fix.items():
                project.set(path, value)
                done.append(f"{path} = {value!r}  ({issue.id})")
    return done


def format_issues(issues: list[CompatIssue]) -> str:
    if not issues:
        return "Kompatibilität: keine Auffälligkeiten ✓"
    n = {s: sum(1 for i in issues if i.severity == s) for s in SEVERITIES}
    head = "Kompatibilität: " + ", ".join(f"{v} {k}" for k, v in n.items() if v)
    return "\n".join([head] + ["  " + str(i) for i in issues])
