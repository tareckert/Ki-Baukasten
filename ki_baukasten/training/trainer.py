"""
ki_baukasten.training.trainer
=============================

Der allgemeine ``Trainer`` – führt jedes Paradigma mit allen Einstellungen aus.

Was der Trainer übernimmt
-------------------------
* Geräte, Präzision, Checkpointing, Offloading (über ``MemoryManager``)
* Parametergruppen: Weight-Decay-Ausnahmen, schichtweise Lernraten,
  Tensor-Chirurgie-Overrides; **mehrere Optimierer** (z. B. GAN)
* Gradientenakkumulation, Loss-Scaling, Clipping (Norm/Wert/AGC),
  Gradientenrauschen, SAM, NaN-Behandlung
* Regularisierung im Verlust: L1, L2, Orthogonalität, Flooding;
  Datenaugmentation: Mixup, Eingaberauschen
* Lernraten-Zeitpläne (pro Schritt), EMA der Gewichte
* Evaluierung, Logging, Callbacks, Curriculum, Checkpoints (speichern/fortsetzen)
* Speichermangel (``memory.oom_strategy = "batch_teilen"``): Batch automatisch teilen und
  per Akkumulation weiterrechnen – das Training bricht nicht ab, das Ergebnis bleibt gleich

Ablauf eines Optimierungsschritts (``optimize``)
------------------------------------------------
::

    Verlust (+ Regularisierung) → /Akkumulation → backward (ggf. skaliert)
      └─ alle n Mikro-Batches: unscale → NaN-Prüfung → Gradientenrauschen → Clipping
         → Callbacks → (SAM) → optimizer.step → zero_grad → Zeitplan → Tensor-Constraints → EMA
"""

from __future__ import annotations

import contextlib
import copy
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
from torch import nn

from ..core import CompositionError, ConfigError, KIBaukastenError, TrainingError, format_number
from ..memory import MemoryConfig, MemoryManager
from ..memory.execution import batch_len, free_memory, is_oom, split_batch
from .config import TrainingConfig
from ..core.runtime import numerics_state, restore_numerics
from .step_diagnosis import DIAGNOSE_TYPES, diagnosis_code, first_step_diagnosis
from .data_utils import (CurriculumSampler, TokenBudgetBatchSampler, as_dataset, batched_difficulties, class_weight_tensor,
                         collate, find_collate, make_loader, sequence_lengths, split_dataset, to_device)
from .distributed import DistributedContext
from .logger import RunLogger, memory_now
from .losses import build_losses


def set_seed(seed: int | None, deterministic: bool = False) -> None:
    """Setzt alle Zufallsquellen (Python, NumPy, PyTorch)."""
    if seed is None:
        return
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2 ** 32))
    except ImportError:
        pass
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


class EMA:
    """Exponentiell gleitender Mittelwert der Gewichte (fp32-Schattenkopie).

    Mit Aufwärmphase: effektive Abklingrate ``min(decay, (1 + n) / (10 + n))`` nach ``n`` Aktualisierungen
    (wie TensorFlow/timm) – sonst bestünde die EMA nach kurzen Läufen fast nur aus den Startgewichten.
    Gemittelt werden nur **trainierbare** Parameter (eine eingefrorene LoRA-Basis braucht keinen Schatten) und
    Gleitkomma-Puffer wie BatchNorm-Statistiken; später trainierbar werdende Parameter (LISA, schrittweises
    Auftauen) bekommen ihren Schatten beim ersten Mal. Die Aktualisierung läuft gebündelt (``torch._foreach``),
    die Auswertung tauscht die Daten aus statt alle Gewichte zu kopieren.
    """

    def __init__(self, model: nn.Module, decay: float, warmup: bool = True):
        self.decay, self.warmup, self.updates = decay, warmup, 0
        self.shadow = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.buffers = {n: b.detach().float().clone() for n, b in model.named_buffers()
                        if b.is_floating_point() and b.numel()}

    def current_decay(self) -> float:
        return min(self.decay, (1 + self.updates) / (10 + self.updates)) if self.warmup else self.decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.current_decay()
        self.updates += 1
        pairs = []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            s = self.shadow.get(n)
            if s is None:
                self.shadow[n] = p.detach().float().clone()
                continue
            pairs.append((s, p.detach()))
        for n, b in model.named_buffers():
            s = self.buffers.get(n)
            if s is not None and s.shape == b.shape:
                pairs.append((s, b.detach()))
        if not pairs:
            return
        shadows = [s for s, _ in pairs]
        params = [p if p.dtype == torch.float32 and p.device == s.device else p.float().to(s.device)
                  for s, p in pairs]
        torch._foreach_lerp_(shadows, params, 1 - d)

    def _targets(self, model: nn.Module) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        for n, p in model.named_parameters():
            if n in self.shadow:
                yield p, self.shadow[n]
        for n, b in model.named_buffers():
            s = self.buffers.get(n)
            if s is not None and s.shape == b.shape:
                yield b, s

    @contextlib.contextmanager
    def applied(self, model: nn.Module) -> Iterator[None]:
        """Kontext: Modell nutzt vorübergehend die EMA-Gewichte (fp32: Daten getauscht statt kopiert)."""
        saved: list[tuple[torch.Tensor, torch.Tensor, bool]] = []
        with torch.no_grad():
            for t, s in self._targets(model):
                if t.dtype == s.dtype and t.device == s.device:
                    saved.append((t, t.data, True))
                    t.data = s
                else:
                    saved.append((t, t.detach().clone(), False))
                    t.copy_(s.to(t.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for t, old, swapped in saved:
                    if swapped:
                        t.data = old
                    else:
                        t.copy_(old)

    def copy_to(self, model: nn.Module) -> None:
        with torch.no_grad():
            for t, s in self._targets(model):
                t.copy_(s.to(t.dtype))

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow, "buffers": self.buffers, "updates": self.updates}

    def load_state_dict(self, state: dict) -> None:
        self.decay, self.shadow = state["decay"], state["shadow"]
        self.buffers = state.get("buffers", self.buffers)
        self.updates = state.get("updates", 10 ** 6)       # alte Checkpoints: Aufwärmen vorbei


_LAYER_RX = re.compile(r"(?:^|\.)(?:blocks|layers|encoder_blocks|stages)\.(\d+)\.")


class Trainer:
    """Allgemeiner Trainer (siehe Modul-Dokumentation).

    Args:
        model:   das zu trainierende Modell.
        config:  ``TrainingConfig``.
        memory:  ``MemoryConfig`` (Gerät, Präzision, Checkpointing ...).
        surgeon: optionaler ``TensorSurgeon`` (Gradienten-Hooks, Overrides, Constraints).
        teacher: optionales Lehrer-Modell für das Paradigma ``distillation`` (statt aus der Konfiguration).
        callbacks: zusätzliche Callback-Objekte (zur Laufzeit, z. B. Pruning-Masken halten).

    ``trainer.penalties`` ist eine Liste von Funktionen ``() → Tensor``, deren Werte zum
    Verlust addiert werden (z. B. EWC beim Weiterlernen).
    """

    def __init__(self, model: nn.Module, config: TrainingConfig | None = None, memory: MemoryConfig | None = None,
                 surgeon: Any = None, teacher: nn.Module | None = None, callbacks: list | None = None,
                 log_backends: list | None = None, run_name: str = "training", run_config: dict | None = None):
        self.cfg = (config or TrainingConfig()).validate()
        # Numerik-Schalter von außen merken: nach jedem Training wird dieser Zustand wiederhergestellt.
        self._outer_numerics = numerics_state()
        set_seed(self.cfg.seed, self.cfg.deterministic)
        self.mem = MemoryManager(memory)
        self.dist = DistributedContext(self.cfg.distributed, self.mem.device)
        self.logger = RunLogger(self.cfg.logging, self.cfg.verbose, self.dist.main, log_backends,
                                self.cfg.log_every_steps)
        self.run_name = run_name
        self.run_config = run_config
        self._neftune = None
        self.mem.device = self.dist.device
        self.device = self.mem.device
        self.model = self.mem.prepare_model(model, training=True)
        self.model = self.dist.wrap(self.model, self.cfg.paradigm.name, self.mem.precision)
        self.raw_model = model
        self.surgeon = surgeon
        if surgeon is not None:
            surgeon.install_hooks()
        self.teacher_model = teacher
        self.penalties: list[Callable[[], torch.Tensor]] = []
        self.paradigm = self.cfg.paradigm.build()
        self.losses = build_losses(self.cfg.losses)
        self.scaler = self.mem.grad_scaler()
        if self.cfg.regularization.sam_rho > 0 and self.scaler is not None:
            raise ConfigError("SAM ist nicht mit fp16-Loss-Scaling kombinierbar – nutze bf16 oder fp32.")
        self.paradigm.setup(self)
        self._install_neftune()
        self.optimizers: dict[str, torch.optim.Optimizer] = {}
        self.group_params: dict[str, list[nn.Parameter]] = {}
        self._build_optimizers()
        self.schedulers: dict[str, Any] = {}
        self.ema = EMA(self.model, self.cfg.ema.decay, self.cfg.ema.warmup) if self.cfg.ema.enabled else None
        #: Laufzeitwerte der Regler (``training.autopilot``): überdecken Einstellungen nur in diesem Trainer –
        #: ``lr_scale`` (Gesamtfaktor auf die Lernrate), ``max_norm``/``clip_mode`` (Clipping),
        #: ``accumulation_factor`` (effektive Batchgröße). Die Konfiguration selbst bleibt unverändert.
        self.live: dict[str, Any] = {}
        #: Protokoll aller Anpassungen der Regler: ``{"step", "controller", "setting", "old", "new", "reason"}``
        self.adjustments: list[dict[str, Any]] = []
        from .autopilot import build_controllers

        self.controllers = build_controllers(self.cfg)
        self.callbacks = [spec.build() for spec in self.cfg.callbacks] + self.controllers + list(callbacks or [])
        self.global_step = 0
        self.epoch = 0
        self.total_steps = 0
        self._stream_iter: Any = None                 # laufender Datenstrom (IterableDataset) zwischen Epochen
        self._difficulty_cache: dict[tuple, list[float]] = {}
        self.history: list[dict[str, Any]] = []
        self.should_stop = False
        #: Warum das letzte Training endete: max_steps · epochs · time_limit · early_stopping · nan · user · callback
        self.stop_reason: str | None = None
        self.skipped_steps = 0          # wegen NaN/Inf übersprungene Schritte (für Project.diagnose)
        self.loss_spikes = 0            # erkannte Verlust-Spitzen
        self._micro: dict[str, int] = defaultdict(int)
        self._pending: set[str] = set()
        self._split = 1                          # >1 nach Speichermangel: Batch wird in so viele Stücke geteilt
        self._first_step_done = False           # bis zum ersten gelungenen Schritt: Erstschritt-Diagnose
        self._first_eval_done = False           # dasselbe für die erste Auswertung
        self._seen = [0, 0, time.time()]         # Beispiele, Tokens, Zeitpunkt seit der letzten Ausgabe
        self._loss_ema: float | None = None      # Spitzen-Schutz: gleitender Mittelwert des Verlusts
        self._guard_steps = 0
        self._spike_run = 0                       # Spitzen in Folge (→ Neukalibrierung)
        self._progress_mark = (0, 0)              # (NaN-Sprünge, Spitzen) beim letzten erfolgreichen Schritt
        self._resume_data: dict | None = None     # Datenposition aus einem Checkpoint (mitten in der Epoche)
        self.final_weights: str | None = None     # welche Gewichte das Modell nach fit() hat
        self._spike_sum: dict[str, torch.Tensor] = {}
        self._spike_n: dict[str, int] = {}
        self._good_state: tuple | None = None    # Sicherungsstand für spike_action = rollback
        self._grok: dict[int, torch.Tensor] = {}
        self._slow: dict[int, torch.Tensor] = {}
        mw = self.mem.cfg.master_weights
        #: float32-Hauptgewichte für 16-Bit-Parameter (siehe memory.master_weights)
        self._use_masters = mw == "an" or (mw == "auto" and self.mem.cfg.param_dtype in ("float16", "bfloat16"))
        self._masters: dict[int, torch.Tensor] = {}
        self._la_count: dict[str, int] = defaultdict(int)
        self._dp_sum: dict[int, torch.Tensor] = {}
        self._collector: Any = None              # sammelt Vorhersagen während evaluate() (Metriken)
        #: Vorhersagen + Ziele der letzten Auswertung (``metrics.Collector``) – für Bootstrap-Intervalle (assess)
        self.last_collector: Any = None
        self.class_weight: torch.Tensor | None = None
        self._warned_metrics: set[str] = set()
        self.val_data: Any = None
        self._resumed = False
        #: optional ``f(pred, target) -> (pred, target)``: Regressionsziele vor den Metriken zurückrechnen
        #: (z. B. CSV mit ``target_scaling`` → Fehler in echten Einheiten).
        self.target_inverse: Callable | None = None
        if self.cfg.privacy.enabled:
            if any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in self.model.modules()):
                raise ConfigError("DP-SGD (training.privacy) braucht Gradienten pro Beispiel – BatchNorm mischt Beispiele "
                                  "eines Batches. Tipp: GroupNorm/LayerNorm verwenden.", "training.privacy.enabled")
            if self.scaler is not None:
                raise ConfigError("DP-SGD (training.privacy) ist nicht mit fp16-Loss-Scaling kombinierbar.")
            self._split = max(1, self.cfg.batch_size)   # jedes Beispiel einzeln rechnen (Gradient pro Beispiel)

    @property
    def _pin(self) -> bool:
        """Gepinnter Speicher: ``training.pin_memory`` (None = automatisch an auf CUDA)."""
        pin = self.cfg.pin_memory
        return self.device.type == "cuda" if pin is None else bool(pin)

    @property
    def accumulation(self) -> int:
        """Effektive Akkumulationsschritte (Einstellung × automatische Batch-Teilung × Regler ``batch_growth``)."""
        return self.cfg.gradient_accumulation_steps * self._split * int(self.live.get("accumulation_factor", 1))

    @property
    def module(self) -> nn.Module:
        """Das eigentliche Modell (ohne DDP-Hülle) – für Vorhersage, Speichern, Export."""
        return self.dist.unwrap(self.model)

    # ===================================================================== NEFTune
    def _install_neftune(self) -> None:
        """NEFTune (Jain et al. 2023): im Training gleichverteiltes Rauschen der Stärke α/√(Länge·Dimension) auf die
        Einbettungen – verbessert Feintuning von Sprachmodellen ohne Mehrkosten. Aus bei Auswertung/Generierung."""
        alpha = self.cfg.regularization.neftune_alpha
        if alpha <= 0 or self._neftune is not None:
            return
        raw = getattr(self.model, "_orig_mod", self.model)
        embed = getattr(self.module, "embed", None)
        if not isinstance(embed, nn.Embedding):
            embed = next((m for m in raw.modules() if isinstance(m, nn.Embedding)), None)
        if embed is None:
            self.log("⚠ neftune_alpha: keine Einbettungsschicht gefunden – ignoriert.", "warnung")
            return

        def hook(module: nn.Module, args: Any, output: torch.Tensor) -> torch.Tensor:
            if module.training and output.dim() == 3:
                length, dim = output.shape[1], output.shape[2]
                return output + torch.empty_like(output).uniform_(-1.0, 1.0) * (alpha / math.sqrt(length * dim))
            return output

        self._neftune = embed.register_forward_hook(hook)

    # ===================================================================== Aufbau
    def collect(self, pred: Any, target: Any, kind: str = "auto") -> None:
        """Von Paradigmen in der Evaluierung aufgerufen: Vorhersagen für die Metriken sammeln."""
        if self._collector is not None:
            self._collector.add(pred, target, kind)

    def log(self, text: str, kind: str = "info") -> None:
        """Meldung an alle Logger-Ziele (``kind``: info, warnung, eval, fortschritt, detail, debug)."""
        self.logger.message(kind, text)

    def record_adjustment(self, controller: str, setting: str, old: Any, new: Any, reason: str) -> dict[str, Any]:
        """Eine Anpassung eines Reglers protokollieren (``trainer.adjustments``, Protokoll, ``TrainResult``)."""
        def plain(v: Any) -> Any:
            return float(v) if isinstance(v, torch.Tensor) else v

        entry = {"step": self.global_step, "controller": controller, "setting": setting, "old": plain(old),
                 "new": plain(new), "reason": reason}
        self.adjustments.append(entry)
        ap = getattr(self.cfg, "autopilot", None)
        if ap is None or ap.log_adjustments:
            def fmt(v: Any) -> str:
                return f"{v:.4g}" if isinstance(v, float) else str(v)

            self.log(f"  ⚙ Autopilot [{controller}] {setting}: {fmt(entry['old'])} → {fmt(entry['new'])} – {reason}")
        return entry

    def _layer_scale(self, name: str, n_layers: int) -> float:
        d = self.cfg.layerwise_lr_decay
        if d is None or n_layers == 0:
            return 1.0
        m = _LAYER_RX.search(name)
        if m:
            return d ** (n_layers - int(m.group(1)))
        if any(k in name for k in ("embed", "pos", "prefix", "stem")):
            return d ** (n_layers + 1)
        return 1.0

    def _param_groups(self, named: list[tuple[str, nn.Parameter]], spec: Any) -> list[dict]:
        base_lr = float(getattr(spec.args, "lr", 1e-3))
        base_wd = float(getattr(spec.args, "weight_decay", 0.0))
        patterns = [p.lower() for p in self.cfg.no_decay_patterns]
        indices = [int(m.group(1)) for n, _ in named if (m := _LAYER_RX.search(n))]
        n_layers = (max(indices) + 1) if indices else 0
        lora_cfg = getattr(self.mem.cfg, "lora", None)
        plus_ratio = float(lora_cfg.plus_ratio) if lora_cfg is not None and lora_cfg.enabled and lora_cfg.plus_ratio else 0.0
        groups: dict[tuple[float, float], dict] = {}
        seen: set[int] = set()
        for name, p in named:
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            wd = 0.0 if (p.dim() < 2 or any(k in name.lower() for k in patterns)) else base_wd
            scale = self._layer_scale(name, n_layers)
            if plus_ratio and name.endswith("lora_B"):
                scale *= plus_ratio                                  # LoRA+: B lernt schneller als A
            if self.surgeon is not None:
                o = self.surgeon.overrides_for(p)
                scale *= o.get("lr_scale", 1.0)
                wd = o.get("weight_decay", wd)
            key = (round(scale, 12), wd)
            g = groups.setdefault(key, {"params": [], "names": [], "lr": base_lr * scale, "weight_decay": wd})
            g["params"].append(p)
            g["names"].append(name)
        return list(groups.values())

    def _build_optimizers(self) -> None:
        overrides = self.cfg.optimizer_overrides or {}
        for key, named in self.paradigm.optimization_groups(self.model).items():
            spec = self.cfg.optimizer.copy()
            if key in overrides:
                spec.merge(overrides[key])
            groups = self._param_groups(named, spec)
            if not groups:
                continue
            self.optimizers[key] = self.dist.wrap_optimizer(spec.build(groups))
            self.group_params[key] = [p for g in groups for p in g["params"]]
        unknown = set(overrides) - set(self.optimizers)
        if unknown:
            raise ConfigError(f"optimizer_overrides für unbekannte Gruppen {sorted(unknown)}; "
                              f"vorhanden: {sorted(self.optimizers)}", "training.optimizer_overrides")
        if not self.optimizers:
            raise TrainingError("Keine trainierbaren Parameter gefunden (alles eingefroren?).")

    def _build_schedulers(self, total: int) -> None:
        self.schedulers = {k: self.cfg.scheduler.build(opt, total) for k, opt in self.optimizers.items()}

    # ===================================================================== Hilfen für Paradigmen
    def autocast(self) -> contextlib.AbstractContextManager:
        """Kontext für Forward-Berechnungen (gemischte Präzision, Aktivierungs-Offload)."""
        return self.mem.autocast()

    def model_aux_loss(self) -> torch.Tensor | None:
        """Hilfsverluste des Modells (MoE, VQ, Sparsity …) einsammeln."""
        target = getattr(self.model, "_orig_mod", self.model)
        return target.collect_aux_losses() if hasattr(target, "collect_aux_losses") else None

    def augment(self, inputs: Any, targets: Any) -> tuple[Any, Any]:
        """Augmentierung (Spiegeln, Ausschnitt, Ausradieren, CutMix, Token-Rauschen), Eingaberauschen, Mixup."""
        r = self.cfg.regularization
        a = self.cfg.augmentation
        if isinstance(inputs, torch.Tensor) and not inputs.is_floating_point() and inputs.dim() == 2 and a.token_noise:
            vocab = self._num_classes_attr("vocab_size")
            if vocab:
                swap = torch.rand(inputs.shape, device=inputs.device) < a.token_noise
                inputs = torch.where(swap, torch.randint_like(inputs, vocab), inputs)
        if isinstance(inputs, torch.Tensor) and inputs.is_floating_point() and inputs.dim() in (3, 4) \
                and (a.spec_freq_masks or a.spec_time_masks):
            from ..data.specaugment import spec_augment

            inputs = spec_augment(inputs, a.spec_freq_masks, a.spec_freq_width, a.spec_time_masks, a.spec_time_width)
        # Ziele je Position (Segmentierungsmasken, Token-Labels): kein Mixup/CutMix, Geometrie wird mitgeführt
        dense = isinstance(targets, torch.Tensor) and targets.dim() >= 2 and not targets.is_floating_point()
        if isinstance(inputs, torch.Tensor) and inputs.is_floating_point() and inputs.dim() == 4:
            mask = targets if dense and targets.dim() == 3 and targets.shape[-2:] == inputs.shape[-2:] else None
            inputs, mask = self._augment_images(inputs, mask)
            if mask is not None:
                targets = mask
            if a.cutmix_alpha > 0 and isinstance(targets, torch.Tensor) and not dense and inputs.shape[0] > 1 and \
                    (r.mixup_alpha <= 0 or torch.rand(()) < 0.5):
                return self._cutmix(inputs, targets, a.cutmix_alpha)
        if isinstance(inputs, torch.Tensor) and inputs.is_floating_point():
            if r.input_noise_std > 0:
                inputs = inputs + torch.randn_like(inputs) * r.input_noise_std
            if r.mixup_alpha > 0 and isinstance(targets, torch.Tensor) and not dense and inputs.shape[0] > 1:
                lam = float(torch.distributions.Beta(r.mixup_alpha, r.mixup_alpha).sample())
                perm = torch.randperm(inputs.shape[0], device=inputs.device)
                inputs = lam * inputs + (1 - lam) * inputs[perm]
                if not targets.is_floating_point():
                    n_cls = self._num_classes(targets)
                    onehot = torch.nn.functional.one_hot(targets.long(), n_cls).float()
                    targets = lam * onehot + (1 - lam) * onehot[perm]
                else:
                    targets = lam * targets + (1 - lam) * targets[perm]
        return inputs, targets

    def _augment_images(self, x: torch.Tensor, mask: torch.Tensor | None = None
                        ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Bild-Augmentierung; eine Segmentierungsmaske ``[N, H, W]`` wird geometrisch genauso verändert."""
        a = self.cfg.augmentation
        n = x.shape[0]
        if a.hflip:
            flip = torch.rand(n, device=x.device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            if mask is not None:
                mask = torch.where(flip[:, None, None], mask.flip(-1), mask)
        if a.vflip:
            flip = torch.rand(n, device=x.device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-2), x)
            if mask is not None:
                mask = torch.where(flip[:, None, None], mask.flip(-2), mask)
        if a.crop_padding:              # Ausschnitte sind Sichten, stack ist ein einziger Kopier-Kernel
            pad = a.crop_padding
            h, w = x.shape[-2:]
            mode = "reflect" if pad < min(h, w) else "constant"
            padded = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode=mode)
            dy = torch.randint(0, 2 * pad + 1, (n,)).tolist()
            dx = torch.randint(0, 2 * pad + 1, (n,)).tolist()
            x = torch.stack([padded[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(n)])
            if mask is not None:
                pm = torch.nn.functional.pad(mask[:, None].float(), (pad, pad, pad, pad), mode=mode)[:, 0].long()
                mask = torch.stack([pm[i, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(n)])
        if a.random_erasing:            # ganzer Batch auf einmal (vorher ein Kernel je Bild)
            h, w = x.shape[-2:]
            dev = x.device
            hit = torch.rand(n, device=dev) < a.random_erasing
            eh = (h * torch.empty(n, device=dev).uniform_(0.1, 0.4)).long().clamp_min(1)
            ew = (w * torch.empty(n, device=dev).uniform_(0.1, 0.4)).long().clamp_min(1)
            y0 = (torch.rand(n, device=dev) * (h - eh + 1)).long()
            x0 = (torch.rand(n, device=dev) * (w - ew + 1)).long()
            ys, xs = torch.arange(h, device=dev), torch.arange(w, device=dev)
            in_y = (ys >= y0[:, None]) & (ys < (y0 + eh)[:, None])
            in_x = (xs >= x0[:, None]) & (xs < (x0 + ew)[:, None])
            erase = in_y[:, :, None] & in_x[:, None, :] & hit[:, None, None]
            x = x.masked_fill(erase[:, None], 0.0)
        return x, mask

    def _cutmix(self, x: torch.Tensor, targets: torch.Tensor, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
        lam = float(torch.distributions.Beta(alpha, alpha).sample())
        h, w = x.shape[-2:]
        ch, cw = int(h * (1 - lam) ** 0.5), int(w * (1 - lam) ** 0.5)
        cy, cx = int(torch.randint(0, h, ())), int(torch.randint(0, w, ()))
        y0, y1 = max(0, cy - ch // 2), min(h, cy + ch // 2)
        x0, x1 = max(0, cx - cw // 2), min(w, cx + cw // 2)
        perm = torch.randperm(x.shape[0], device=x.device)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)
        if not targets.is_floating_point():
            onehot = torch.nn.functional.one_hot(targets.long(), self._num_classes(targets)).float()
            return x, lam * onehot + (1 - lam) * onehot[perm]
        return x, lam * targets + (1 - lam) * targets[perm]

    def _num_classes_attr(self, attr: str) -> int | None:
        cfg = getattr(getattr(self.model, "_orig_mod", self.model), "config", None)
        v = getattr(cfg, attr, None) if cfg is not None else None
        return v if isinstance(v, int) and v > 1 else None

    def _num_classes(self, targets: torch.Tensor) -> int:
        cfg = getattr(getattr(self.model, "_orig_mod", self.model), "config", None)
        for attr in ("output_dim", "num_classes"):
            v = getattr(cfg, attr, None) if cfg is not None else None
            if isinstance(v, int) and v > 1:
                return v
        return int(targets.max()) + 1

    def _regularization_loss(self, params: list[nn.Parameter]) -> torch.Tensor | None:
        r = self.cfg.regularization
        if not (r.l1 or r.l2 or r.orthogonality):
            return None
        total = torch.zeros((), device=self.device)
        for p in params:
            if p.dim() < 2:
                continue
            if r.l1:
                total = total + r.l1 * p.abs().sum()
            if r.l2:
                total = total + r.l2 * p.square().sum()
            if r.orthogonality:
                w = p.reshape(p.shape[0], -1)
                gram = w @ w.T if w.shape[0] <= w.shape[1] else w.T @ w
                total = total + r.orthogonality * (gram - torch.eye(gram.shape[0], device=gram.device)).square().sum()
        return total

    # ===================================================================== Optimierung
    def optimize(self, loss: torch.Tensor, key: str = "main", closure: Callable[[], torch.Tensor] | None = None) -> bool:
        """Backward + (bei vollem Akkumulationszyklus) Optimierungsschritt. ``True`` = Schritt erfolgt."""
        if key not in self.optimizers:
            raise TrainingError(f"Unbekannte Optimierungsgruppe '{key}' (vorhanden: {sorted(self.optimizers)}).")
        r = self.cfg.regularization
        if r.flooding_level is not None:
            loss = (loss - r.flooding_level).abs() + r.flooding_level
        reg = self._regularization_loss(self.group_params[key])
        if reg is not None:
            loss = loss + reg
        if self.penalties and key == self.paradigm.primary_key:
            for fn in self.penalties:
                loss = loss + fn()
        if self.cfg.nan_policy == "raise" and not torch.isfinite(loss.detach()):
            return self._handle_nan(key, "Verlust")
        if self.cfg.stability.spike_guard and key == self.paradigm.primary_key:
            d = loss.detach().float()          # geprüft wird einmal je Optimierungsschritt (keine Sync je Mikro-Batch)
            self._spike_sum[key] = d if key not in self._spike_sum else self._spike_sum[key] + d
            self._spike_n[key] = self._spike_n.get(key, 0) + 1
        if self.cfg.privacy.enabled:
            return self._dp_backward(loss, key, closure)
        scaled = loss / self.accumulation
        last = (self._micro[key] + 1) % self.accumulation == 0
        with self.dist.no_sync(self.model, skip=not last):
            (self.scaler.scale(scaled) if self.scaler is not None else scaled).backward()
        self._micro[key] += 1
        self._pending.add(key)
        if self._micro[key] % self.accumulation:
            return False
        return self._step(key, closure)

    # ------------------------------------------------------------ Stabilität: Verlust-Spitzen
    def _is_spike(self, value: float) -> bool:
        sg = self.cfg.stability
        if not math.isfinite(value):
            return False            # NaN/Inf regelt nan_policy – der Wert darf den Mittelwert nicht vergiften
        spike = (self._loss_ema is not None and self._guard_steps >= sg.spike_warmup
                 and value > sg.spike_factor * max(self._loss_ema, 1e-8))
        if spike:
            self._spike_run += 1
            if self._spike_run >= sg.spike_reset_after:
                # dauerhaft höheres Verlustniveau (Curriculum-Stufe, Auftauen, Pruning): neu kalibrieren statt das
                # Training endlos auszusperren
                self.log(f"ℹ Spike-Schutz: {self._spike_run} Spitzen in Folge – Verlustniveau hat sich verschoben, "
                         f"Mittelwert neu gesetzt ({self._loss_ema:.4g} → {value:.4g}).", "warnung")
                self._loss_ema, self._spike_run = value, 0
                return False
            return True
        self._spike_run = 0
        self._loss_ema = value if self._loss_ema is None else \
            sg.spike_window * self._loss_ema + (1 - sg.spike_window) * value
        self._guard_steps += 1
        return False

    def _handle_spike(self, key: str, value: float) -> bool:
        sg = self.cfg.stability
        self.zero_grad()
        self._micro.clear()
        self._pending.clear()
        self.loss_spikes += 1
        if sg.spike_action == "rollback" and self._good_state is not None:
            model_state, opt_states = self._good_state
            target = getattr(self.model, "_orig_mod", self.model)
            target.load_state_dict(model_state)
            # float32-Hauptgewichte gehören zum verworfenen Stand – beim nächsten Schritt neu aus den
            # zurückgesetzten Gewichten ableiten (sonst würde der Rücksprung sofort wieder überschrieben).
            self._masters.clear()
            for k, o in self.optimizers.items():
                o.load_state_dict(opt_states[k])
            for k, o in self.optimizers.items():
                for g in o.param_groups:
                    g["lr"] *= sg.rollback_lr_factor
                sched = self.schedulers.get(k)
                if sched is not None and hasattr(sched, "base_lrs"):
                    sched.base_lrs = [b * sg.rollback_lr_factor for b in sched.base_lrs]
            self.log(f"⚠ Verlust-Spitze ({value:.4g} > {sg.spike_factor}× Mittel {self._loss_ema:.4g}) – zurück auf "
                     f"den letzten guten Stand, Lernrate × {sg.rollback_lr_factor}.", "warnung")
        else:
            self.log(f"⚠ Verlust-Spitze ({value:.4g} > {sg.spike_factor}× Mittel {self._loss_ema:.4g}) – Schritt "
                     "übersprungen.", "warnung")
        return False

    def _save_good_state(self) -> None:
        import copy as _copy

        target = getattr(self.model, "_orig_mod", self.model)
        model_state = {k: v.detach().to("cpu", copy=True) for k, v in target.state_dict().items()}
        # Optimierer-Zustand ebenfalls auf der CPU – load_state_dict legt ihn beim Zurückspringen wieder aufs Gerät
        self._good_state = (model_state, {k: _to_cpu(_copy.copy(o.state_dict())) for k, o in self.optimizers.items()})

    # ------------------------------------------------------------ Datenschutz: DP-SGD
    def _dp_backward(self, loss: torch.Tensor, key: str, closure: Any) -> bool:
        """Gradient eines einzelnen Beispiels begrenzen und aufsummieren; beim Schritt Rauschen hinzufügen."""
        pc = self.cfg.privacy
        loss.backward()
        params = [p for p in self.group_params[key] if p.grad is not None]
        norm = torch.sqrt(sum(p.grad.float().square().sum() for p in params)) if params else torch.zeros(())
        factor = min(1.0, pc.clip_norm / (float(norm) + 1e-6))
        for p in params:
            acc = self._dp_sum.get(id(p))
            g = p.grad * factor
            self._dp_sum[id(p)] = g if acc is None else acc + g
            p.grad = None
        self._micro[key] += 1
        self._pending.add(key)
        if self._micro[key] % self.accumulation:
            return False
        n = self.accumulation
        for p in self.group_params[key]:
            acc = self._dp_sum.pop(id(p), None)
            if acc is not None:
                noise = torch.randn_like(acc) * (pc.noise_multiplier * pc.clip_norm)
                p.grad = (acc + noise) / n
        return self._step(key, closure)

    def step_with_grads(self, key: str = "main") -> bool:
        """Optimierungsschritt mit bereits gesetzten ``p.grad`` (z. B. geschätzte Gradienten bei Evolution
        Strategies) – inklusive Clipping, Zeitplan, EMA und aller Erweiterungen."""
        self._pending.add(key)
        return self._step(key, None)

    def _handle_nan(self, key: str, what: str) -> bool:
        policy = self.cfg.nan_policy
        if policy == "raise":
            self.stop_reason = "nan"
            raise TrainingError(f"{what} ist NaN/Inf (Schritt {self.global_step}). Tipp: Lernrate senken, "
                                f"Clipping aktivieren, bf16 statt fp16.")
        if policy == "skip":
            self.skipped_steps += 1
            self.optimizers[key].zero_grad(set_to_none=True)
            self._micro[key] = 0
            self._pending.discard(key)
            self.log(f"⚠ {what} NaN/Inf – Schritt übersprungen (Gruppe '{key}').", "warnung")
        return False

    @staticmethod
    def _grads_finite(params: list[nn.Parameter]) -> bool:
        """Alle Gradienten endlich? – gebündelt, mit einer einzigen Synchronisation."""
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return True
        by_device: dict[torch.device, list[torch.Tensor]] = defaultdict(list)
        for g in grads:
            by_device[g.device].append(g)
        flags = [torch.stack(torch._foreach_norm(gs)).sum() for gs in by_device.values()]
        return bool(torch.isfinite(torch.stack([f.to(flags[0].device) for f in flags])).all())

    def _clip_norm(self, params: list[nn.Parameter]) -> tuple[bool, float | None]:
        """Gesamtnorm berechnen, auf ``max_norm`` begrenzen und Endlichkeit prüfen (eine Synchronisation)."""
        c = self.cfg.gradient_clipping
        grads = [p for p in params if p.grad is not None]
        if not grads:
            return True, None
        total = torch.nn.utils.clip_grad_norm_(grads, self.live.get("max_norm", c.max_norm), norm_type=c.norm_type,
                                               foreach=True)
        value = float(total)
        return math.isfinite(value), value

    def _clip(self, params: list[nn.Parameter]) -> float | None:
        c = self.cfg.gradient_clipping
        mode = self.live.get("clip_mode", c.mode)
        grads = [p for p in params if p.grad is not None]
        if not grads or mode == "none":
            return None
        if mode == "norm":
            return float(torch.nn.utils.clip_grad_norm_(grads, self.live.get("max_norm", c.max_norm),
                                                        norm_type=c.norm_type))
        if mode == "value":
            torch.nn.utils.clip_grad_value_(grads, c.clip_value)
            return None
        for p in grads:  # AGC: ‖g‖ ≤ ratio·‖w‖ je Ausgabeeinheit
            w = p.detach().reshape(p.shape[0], -1) if p.dim() > 1 else p.detach().reshape(1, -1)
            g = p.grad.reshape(w.shape)
            wn = w.norm(dim=1, keepdim=True).clamp_min(1e-3)
            gn = g.norm(dim=1, keepdim=True).clamp_min(1e-6)
            g.mul_(torch.clamp(c.agc_ratio * wn / gn, max=1.0))
        return None

    def _step(self, key: str, closure: Callable[[], torch.Tensor] | None) -> bool:
        opt = self.optimizers[key]
        params = self.group_params[key]
        if key in self._spike_sum:
            value = float(self._spike_sum.pop(key)) / max(1, self._spike_n.pop(key, 1))
            if self._is_spike(value):
                return self._handle_spike(key, value)
        self.dist.allreduce_grads(params)
        if self.scaler is not None:
            self.scaler.unscale_(opt)
        r = self.cfg.regularization
        ox = self.cfg.optimizer_extras
        clip_mode = self.live.get("clip_mode", self.cfg.gradient_clipping.mode)
        modifies = ox.gradient_centralization or ox.grokfast_alpha is not None or r.gradient_noise_std > 0
        sam = r.sam_rho > 0 and closure is not None
        grad_norm: float | None = None
        if clip_mode == "norm" and not modifies and not sam:
            # häufigster Fall: Norm berechnen, prüfen und begrenzen in einem Durchgang – eine Synchronisation
            finite, grad_norm = self._clip_norm(params)
        else:
            finite = self.cfg.nan_policy == "ignore" and self.scaler is None or self._grads_finite(params)
        if not finite:
            if self.scaler is not None and self.cfg.nan_policy != "raise":
                # fp16-Überlauf: GradScaler überspringt den Schritt selbst und senkt die Skala.
                self.scaler.step(opt)
                self.scaler.update()
                opt.zero_grad(set_to_none=True)
                self._pending.discard(key)
                return False
            if self.cfg.nan_policy != "ignore":
                return self._handle_nan(key, "Gradient")
        if sam:
            # SAM: zweiter Gradient an der 'schlechtesten' Nachbarstelle (gleicher Batch, gleiche Zufallsmasken,
            # unveränderte BatchNorm-Statistiken); Modifikatoren und Clipping wirken danach auf diesen Gradienten.
            self._sam(params, closure, r.sam_rho)
            if self.cfg.nan_policy != "ignore" and not self._grads_finite(params):
                return self._handle_nan(key, "SAM-Gradient")
        if clip_mode != "norm" or modifies or sam:
            self._modify_gradients(params)
            if r.gradient_noise_std > 0:
                std = r.gradient_noise_std / (1 + self.global_step) ** r.gradient_noise_decay
                for p in params:
                    if p.grad is not None:
                        p.grad.add_(torch.randn_like(p.grad) * std)
            grad_norm = self._clip(params)
        lc = self.cfg.logging
        primary = key == self.paradigm.primary_key or len(self.optimizers) == 1
        if primary and lc.gradients_every_n_steps and (self.global_step + 1) % lc.gradients_every_n_steps == 0:
            self.logger.metrics(self.global_step + 1, {f"{n}": float(p.grad.norm()) for n, p in
                                                       self.model.named_parameters() if p.grad is not None},
                                "gradientennorm", kind="info")
        for cb in self.callbacks:
            cb.on_before_step(self, key)
        # Bei float32-Hauptgewichten (reines 16-Bit-Training) bleiben sie für den ganzen Schritt eingetauscht:
        # Lookahead und die Nachbearbeitung der Tensor-Chirurgie (Masken, Beschränkungen, Ausschnitte) wirken so auf
        # die echten Gewichte – nicht nur auf die gerundete 16-Bit-Kopie, die der nächste Schritt überschreiben würde.
        swapped = self._master_enter(params) if self._use_masters else None
        try:
            if ox.lookahead_k:
                for p in params:
                    if id(p) not in self._slow:
                        self._slow[id(p)] = p.detach().clone()
            if self.surgeon is not None and self.surgeon.needs_pre_step:
                self.surgeon.pre_step(opt)
            if self.scaler is not None:
                self.scaler.step(opt)
                self.scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
            if ox.lookahead_k:
                self._la_count[key] += 1
                if self._la_count[key] % ox.lookahead_k == 0:
                    with torch.no_grad():
                        for p in params:
                            slow = self._slow[id(p)]
                            slow.add_(p.detach() - slow, alpha=ox.lookahead_alpha)
                            p.copy_(slow)
            if self.surgeon is not None:
                self.surgeon.post_step()
        finally:
            if swapped:
                self._master_exit(swapped)
        self._pending.discard(key)
        if key in self.schedulers:
            self.schedulers[key].step()
        if key == self.paradigm.primary_key or len(self.optimizers) == 1:
            self.global_step += 1
            self._last_grad_norm = grad_norm
            if lc.weights_every_n_steps and self.global_step % lc.weights_every_n_steps == 0:
                self._log_weights()
            e = self.cfg.ema
            if self.ema is not None and self.global_step >= e.start_step and self.global_step % e.update_every == 0:
                self.ema.update(self.model)
            sg = self.cfg.stability
            if sg.spike_guard and sg.spike_action == "rollback" and (
                    self._good_state is None or self.global_step % sg.rollback_every == 0):
                self._save_good_state()
            self.mem.after_step(self.global_step)
        return True

    @torch.no_grad()
    def _master_enter(self, params: list[nn.Parameter]) -> list[tuple[nn.Parameter, torch.Tensor, torch.Tensor]]:
        """16-Bit-Parameter gegen ihre float32-Hauptgewichte tauschen: Der Optimierer rechnet (samt Zuständen) in float32."""
        swapped = []
        for p in params:
            if p.dtype in (torch.float16, torch.bfloat16) and p.grad is not None:
                master = self._masters.get(id(p))
                if master is None:            # erster Schritt bzw. nach Rücksprung: aus den 16-Bit-Gewichten ableiten
                    master = self._masters[id(p)] = p.detach().float().clone()
                swapped.append((p, p.data, master))
                p.data = master
                p.grad = p.grad.float()
        return swapped

    @torch.no_grad()
    def _master_exit(self, swapped: list[tuple[nn.Parameter, torch.Tensor, torch.Tensor]]) -> None:
        for p, low, master in swapped:
            low.copy_(master)                   # float32 → 16 Bit (Runden auf den nächsten Wert)
            p.data = low

    @torch.no_grad()
    def _modify_gradients(self, params: list[nn.Parameter]) -> None:
        """Gradient Centralization und Grokfast (training.optimizer_extras)."""
        ox = self.cfg.optimizer_extras
        if ox.gradient_centralization:
            for p in params:
                g = p.grad
                if g is not None and g.dim() > 1:
                    g.sub_(g.mean(dim=tuple(range(1, g.dim())), keepdim=True))
        if ox.grokfast_alpha is not None:
            a, lam = ox.grokfast_alpha, ox.grokfast_lambda
            for p in params:
                g = p.grad
                if g is None:
                    continue
                ema = self._grok.get(id(p))
                ema = g.detach().clone() if ema is None else ema.mul_(a).add_(g, alpha=1 - a)
                self._grok[id(p)] = ema
                g.add_(ema, alpha=lam)

    @torch.no_grad()
    def _log_weights(self) -> None:
        stats: dict[str, float] = {}
        for n, p in self.model.named_parameters():
            if p.numel() == 0:
                continue
            w = p.detach().float()
            stats[f"{n}/norm"] = float(w.norm())
            stats[f"{n}/std"] = float(w.std()) if w.numel() > 1 else 0.0
            self.logger.histogram(self.global_step, f"gewichte/{n}", w)
        self.logger.metrics(self.global_step, stats, "gewichte", kind="info")

    def _sam(self, params: list[nn.Parameter], closure: Callable[[], torch.Tensor], rho: float) -> None:
        """Sharpness-Aware Minimization: Gradient an der 'schlechtesten' Nachbarstelle bestimmen."""
        grads = [p.grad for p in params if p.grad is not None]
        norm = torch.norm(torch.stack([g.norm() for g in grads])) + 1e-12
        eps = {}
        with torch.no_grad():
            for p in params:
                if p.grad is None:
                    continue
                e = p.grad * (rho / norm)
                p.add_(e)
                eps[p] = e
        for p in params:
            p.grad = None
        stats = [(m, {k: v.clone() for k, v in m.named_buffers(recurse=False)}) for m in self.model.modules()
                 if isinstance(m, nn.modules.batchnorm._NormBase) and m.training and m.track_running_stats]
        loss2 = closure()
        loss2.backward()
        with torch.no_grad():
            for m, buffers in stats:                  # BatchNorm-Statistiken nur einmal je Schritt fortschreiben
                for k, v in buffers.items():
                    getattr(m, k).copy_(v)
            for p, e in eps.items():
                p.sub_(e)
        self.dist.allreduce_grads(params)

    def flush(self) -> None:
        """Führt angefangene Akkumulationszyklen aus (z. B. am Epochenende)."""
        for key in list(self._pending):
            if self._micro[key] % self.accumulation:
                self._micro[key] = 0
                self._step(key, None)

    def zero_grad(self, key: str | None = None) -> None:
        for k, opt in self.optimizers.items():
            if key is None or k == key:
                opt.zero_grad(set_to_none=True)

    # ===================================================================== Daten
    def _loaders(self, train: Any, val: Any) -> tuple[Any, Any]:
        c = self.cfg
        if not isinstance(train, torch.utils.data.DataLoader):
            ds = as_dataset(train)
            if isinstance(ds, torch.utils.data.IterableDataset):       # Datenstrom: keine Länge, kein Mischen, keine Aufteilung
                ignored = [n for n, on in (("Curriculum", c.curriculum.strategy != "none"),
                                           ("Token-Budget", bool(c.max_tokens_per_batch)), ("Klassengewichte", c.class_weights != "keine"),
                                           ("Klassen-Ausgleich", c.balance_classes), ("validation_split", val is None and c.validation_split > 0))
                           if on]
                if ignored:
                    self.log(f"⚠ Datenstrom (IterableDataset): {', '.join(ignored)} wird ignoriert – Validierungsdaten "
                             "bitte getrennt übergeben.", "warnung")
                train_loader = make_loader(ds, c.batch_size, False, c.drop_last, c.num_workers, self._pin, None)
                self.val_data = val
                val_loader = make_loader(val, c.eval_batch_size or c.batch_size, False, False, c.num_workers, self._pin) \
                    if val is not None else None
                return train_loader, val_loader
            if val is None and c.validation_split > 0:
                ds, val = split_dataset(ds, c.validation_split, c.seed, c.validation_strategy)
            sampler = self.dist.sampler(ds, c.shuffle, c.seed or 0)
            if sampler is not None and c.curriculum.strategy != "none":
                self.log("⚠ Curriculum wird im verteilten Training ignoriert (DistributedSampler).")
            elif c.curriculum.strategy != "none":
                key = (id(ds), c.curriculum.strategy)
                if key not in self._difficulty_cache:               # einmal je Datensatz, gebatcht statt Element für Element
                    self._difficulty_cache = {key: batched_difficulties(ds, c.curriculum.strategy)}
                sampler = CurriculumSampler(self._difficulty_cache[key], c.curriculum.start_fraction,
                                            c.curriculum.full_after_fraction,
                                            lambda: self.global_step / max(1, self.total_steps), c.shuffle, c.seed or 0)
            if c.class_weights != "keine":
                self.class_weight = class_weight_tensor(ds, c.class_weights)
                if self.class_weight is None:
                    self.log("⚠ class_weights: keine ganzzahligen Klassen-Ziele gefunden – ignoriert.", "warnung")
                else:
                    self.log("  Klassengewichte: " + ", ".join(f"{w:.3g}" for w in self.class_weight.tolist()), "detail")
            if c.balance_classes and sampler is None:
                sampler = _balanced_sampler(ds, c.seed or 0)
                if sampler is None:
                    self.log("⚠ balance_classes: keine ganzzahligen Klassen-Ziele gefunden – ignoriert.", "warnung")
            train_loader = None
            if c.max_tokens_per_batch:
                lengths = sequence_lengths(ds)
                if sampler is not None:
                    self.log("⚠ max_tokens_per_batch wird mit Curriculum, Klassen-Ausgleich oder verteiltem Training nicht "
                             "kombiniert – feste Batchgröße.", "warnung")
                elif lengths is None:
                    self.log("⚠ max_tokens_per_batch: Längen der Beispiele nicht ermittelbar (nur Tensor-Daten) – feste Batchgröße.",
                             "warnung")
                else:
                    batcher = TokenBudgetBatchSampler(lengths, c.max_tokens_per_batch, c.shuffle, c.seed or 0, drop_last=c.drop_last)
                    train_loader = torch.utils.data.DataLoader(ds, batch_sampler=batcher, num_workers=c.num_workers,
                                                               pin_memory=self._pin, collate_fn=find_collate(ds) or collate)
                    self.log(f"  Token-Budget: {len(batcher)} Batches à höchstens {c.max_tokens_per_batch} Tokens", "detail")
            if train_loader is None:
                train_loader = make_loader(ds, c.batch_size, c.shuffle, c.drop_last, c.num_workers, self._pin, sampler)
        else:
            train_loader = train
        self.val_data = val                      # für Kalibrierung/Erklärungen nach dem Training
        val_loader = None
        if val is not None:
            val_loader = make_loader(val, c.eval_batch_size or c.batch_size, False, False, c.num_workers, self._pin)
        return train_loader, val_loader

    # ===================================================================== Training
    def fit(self, train_data: Any = None, val_data: Any = None, extend: bool = False) -> list[dict[str, Any]]:
        """Trainiert gemäß Konfiguration; liefert die Historie (Liste von Metrik-dicts).

        Paradigmen mit eigener Schleife (z. B. ``reinforcement``) brauchen keine Daten.

        ``extend=True``: **weitertrainieren** mit dem vorhandenen Zustand (Optimierer-Zustände, EMA, Schrittzähler,
        Callbacks) – es folgen weitere ``training.epochs`` Epochen (bzw. ``max_steps`` Schritte) mit neuem Zeitplan.

        Endet das Training mit einem Fehler oder per Strg+C, erfahren die Logger-Ziele den Status
        (``fehler``/``abgebrochen``) – z. B. die Experiment-Datenbank markiert den Lauf entsprechend.
        """
        # Numerik-Schalter (Determinismus, Matmul-Präzision, cuDNN) gelten nur während des Trainings.
        if self.cfg.deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
        self.mem.apply_numerics()
        try:
            return self._fit(train_data, val_data, extend)
        except BaseException as exc:
            self.logger.close("abgebrochen" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "fehler")
            raise
        finally:
            restore_numerics(self._outer_numerics)

    def _fit(self, train_data: Any, val_data: Any, extend: bool) -> list[dict[str, Any]]:
        if hasattr(self.paradigm, "run"):
            self.logger.start(self.run_name, self.run_config if self.run_config is not None else
                              {"training": self.cfg.to_dict(), "memory": self.mem.cfg.to_dict()})
            history = self.paradigm.run(self)
            self.logger.close()
            return history
        if train_data is None:
            raise TrainingError(f"Paradigma '{self.cfg.paradigm.name}' braucht Trainingsdaten.")
        c = self.cfg
        train_loader, val_loader = self._loaders(train_data, val_data)
        try:
            n_batches: int | None = len(train_loader)
        except TypeError:
            n_batches = None                                       # Datenstrom ohne Länge
        if n_batches is None:
            if c.steps_per_epoch is None and c.max_steps is None:
                raise TrainingError("Ein Datenstrom (IterableDataset) hat keine Länge – training.steps_per_epoch (Schritte je "
                                    "Epoche) oder training.max_steps setzen.")
            steps_per_epoch = c.steps_per_epoch or c.max_steps
        else:
            steps_per_epoch = max(1, math.ceil(n_batches / c.gradient_accumulation_steps))
            if c.steps_per_epoch:
                steps_per_epoch = min(steps_per_epoch, c.steps_per_epoch)
        epoch_cap = c.steps_per_epoch if (c.steps_per_epoch or n_batches is None) else None
        stream = n_batches is None
        self.stop_reason = None
        if extend:
            self.should_stop = False
            self.total_steps = self.global_step + (c.max_steps or c.epochs * steps_per_epoch)
            self._build_schedulers(self.total_steps - self.global_step)         # neuer Zeitplan für den Abschnitt
        else:
            self.total_steps = c.max_steps or c.epochs * steps_per_epoch
            if not self.schedulers:
                self._build_schedulers(self.total_steps)
        epoch_limit = self.epoch + c.epochs if extend else c.epochs
        if c.resume_from and not self._resumed:
            self._resumed = True
            self._resume(c.resume_from)
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.start(self.run_name, self.run_config if self.run_config is not None else
                          {"training": c.to_dict(), "memory": self.mem.cfg.to_dict()})
        self.log(f"▶ Training: Paradigma '{c.paradigm.name}', {format_number(n_params)} trainierbare Parameter, "
                 f"{self.total_steps} Schritte, Gerät {self.device}"
                 + (f", {self.dist.info.world_size} Prozesse ({c.distributed.strategy})" if self.dist.active else ""))
        if self.logger.run is not None and any(not type(b).__name__.startswith("Console")
                                               for b in self.logger.backends):
            self.log(f"  Protokolle: {self.logger.run.directory}", "detail")
        self._announce_final_weights()
        self._opt_restore([o for o in self._averaging_optimizers() if not o.param_groups[0].get("train_mode", True)])
        for cb in self.callbacks:
            cb.on_train_start(self)
        start = time.time()
        self.train_loader = train_loader              # z. B. für die BatchNorm-Neuberechnung nach SWA
        running: dict[str, list[float]] = defaultdict(list)
        epoch = self.epoch
        resume = self._resume_data
        self._resume_data = None
        stalled = 0                                   # Batches seit dem letzten erfolgreichen Schritt
        while not self.should_stop and self.global_step < self.total_steps:
            self._train_mode()
            if hasattr(getattr(train_loader, "sampler", None), "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            if resume is not None and resume.get("epoch_rng") is not None:
                self._set_rng(resume["epoch_rng"])    # gleiche Reihenfolge wie im unterbrochenen Lauf
            self._epoch_rng = self.rng_snapshot()
            self._batch_in_epoch = 0
            epoch_start_step = self.global_step
            if stream and self._stream_iter is not None:
                batches = self._stream_iter                        # der Strom läuft über Epochen hinweg weiter
            else:
                batches = iter(train_loader)
                if stream:
                    self._stream_iter = batches
            if resume is not None:
                for _ in range(int(resume.get("batch_in_epoch", 0))):   # schon verarbeitete Batches überspringen
                    if next(batches, None) is None:
                        break
                    self._batch_in_epoch += 1
                if resume.get("rng") is not None:
                    self._set_rng(resume["rng"])      # Zufall (Dropout, Augmentierung) genau wie ohne Unterbrechung
                resume = None
            for batch in batches:
                self._batch_in_epoch += 1
                batch = self._cast(to_device(batch, self.device, non_blocking=self._pin))
                self._count(batch)
                before = self.global_step
                metrics = self._train_step(batch)
                for k, v in metrics.items():
                    if isinstance(v, torch.Tensor):
                        running[k].append(v.detach())          # bleibt auf dem Gerät – keine Synchronisation
                    elif isinstance(v, (int, float)) and math.isfinite(v):
                        running[k].append(float(v))
                for cb in self.callbacks:
                    cb.on_batch_end(self)
                self._check_time(start)
                if self.global_step == before:
                    stalled += 1
                    self._check_stalled(stalled)
                    if self.should_stop:
                        break
                    continue
                stalled = 0
                self._progress_mark = (self.skipped_steps, self.loss_spikes)
                self._after_step(running, start, val_loader)
                if self.should_stop or self.global_step >= self.total_steps:
                    break
                if epoch_cap and self.global_step - epoch_start_step >= epoch_cap:
                    break                                          # „Epoche“ nach so vielen Schritten (training.steps_per_epoch)
            else:
                if stream:
                    self._stream_iter = None                       # Strom zu Ende: nächste Epoche beginnt von vorn
            before = self.global_step
            self.flush()
            if self.global_step > before:              # angefangener Akkumulationszyklus: wie jeder andere Schritt
                self._after_step(running, start, val_loader)
            epoch += 1
            self.epoch = epoch
            self._batch_in_epoch = 0                  # Epochengrenze: ein hier gespeicherter Stand beginnt die nächste
            self._epoch_rng = None                    # Epoche von vorn (sonst würde das Fortsetzen sie überspringen)
            epoch_metrics: dict[str, Any] = {}
            if val_loader is not None and c.eval_every_steps is None:
                epoch_metrics = self._run_eval(val_loader)
            for cb in self.callbacks:
                cb.on_epoch_end(self, epoch - 1, epoch_metrics)
            if c.max_steps is None and epoch >= epoch_limit:
                break
        if self.stop_reason is None:
            if self.should_stop:
                self.stop_reason = "callback"          # ein Callback (oder Code) hat ohne Grund gestoppt
            else:
                self.stop_reason = "max_steps" if c.max_steps is not None else "epochs"
        self._opt_eval()                           # Schedule-Free: die Endgewichte sind der Mittelwert x
        self.final_weights = self._resolve_final_weights()
        if self.final_weights == "ema":
            self.ema.copy_to(self.model)          # das Modell ist danach genau das bewertete (EMA-)Modell
        for cb in self.callbacks:
            cb.on_train_end(self)
        self.log(f"  Endgewichte: {_FINAL_TEXT[self.final_weights]} (training.final_weights = "
                 f"{c.final_weights}).", "detail")
        self.log(f"■ Training beendet nach {self.global_step} Schritten ({time.time() - start:.1f} s).")
        self.logger.close()
        return self.history

    def _train_step(self, batch: Any) -> dict[str, Any]:
        """Ein Trainingsschritt – bei Speichermangel automatisch in kleinere Stücke geteilt.

        Scheitert der **erste** Schritt an einer unpassenden Zusammenstellung (Formen, Datentypen, Aufruf), wird die
        kryptische PyTorch-Meldung in eine ``TrainingError`` mit Kontext und Hinweisen übersetzt
        (``training.step_diagnosis``)."""
        mc = self.mem.cfg
        while True:
            try:
                if self._split == 1:
                    out = self.paradigm.training_step(self, batch)
                    self._first_step_done = True
                    return out
                collected: dict[str, list[Any]] = defaultdict(list)
                for part in split_batch(batch, self._split):
                    for k, v in self.paradigm.training_step(self, part).items():
                        if isinstance(v, (int, float, torch.Tensor)):
                            collected[k].append(v.detach() if isinstance(v, torch.Tensor) else float(v))
                self._first_step_done = True
                return mean_metrics(collected, as_tensor=True)
            except Exception as exc:  # noqa: BLE001 - nur Speicherfehler werden behandelt
                n = batch_len(batch)
                if mc.oom_strategy != "batch_teilen" or not is_oom(exc) or self._split >= min(mc.oom_max_splits, n):
                    if (not self._first_step_done and isinstance(exc, DIAGNOSE_TYPES) and not is_oom(exc)
                            and not isinstance(exc, KIBaukastenError)):
                        code, paths = diagnosis_code(str(exc))
                        raise CompositionError(first_step_diagnosis(self, batch, exc), code, paths) from exc
                    raise
                self.zero_grad()
                self._micro.clear()
                self._pending.clear()
                free_memory()
                self._split *= 2
                self.log(f"⚠ Speichermangel – Batch wird ab jetzt in {self._split} Stücke geteilt "
                         f"(effektive Batchgröße bleibt gleich, Akkumulation {self.accumulation}).", "warnung")

    def _cast(self, batch: Any) -> Any:
        """Gleitkomma-Eingaben in den Datentyp der Gewichte bringen (memory.param_dtype ≠ float32)."""
        dtype = self.mem.cfg.param_dtype
        if dtype == "float32":
            return batch
        from ..memory.manager import DTYPES

        target = DTYPES[dtype]
        from torch.utils._pytree import tree_map

        return tree_map(lambda t: t.to(target) if isinstance(t, torch.Tensor) and t.is_floating_point() else t, batch)

    def _count(self, batch: Any) -> None:
        inputs = batch.get("inputs") if isinstance(batch, dict) else None
        self._seen[0] += _batch_size(batch)
        if isinstance(inputs, torch.Tensor) and not inputs.is_floating_point() and inputs.dim() == 2:
            self._seen[1] += inputs.numel()

    def _after_step(self, running: dict[str, list[float]], start: float, val_loader: Any) -> None:
        c = self.cfg
        lc = c.logging
        opt = self.optimizers.get(self.paradigm.primary_key) or next(iter(self.optimizers.values()))
        lrs = [g["lr"] for g in opt.param_groups]
        lr = max(lrs)                      # Basis-Lernrate (bei schichtweisem Abfall haben tiefe Schichten weniger)
        last = LazyMetrics({k: v[-1] for k, v in running.items() if v})   # Umwandlung erst, wenn jemand liest
        last["lr"] = lr
        for cb in self.callbacks:
            cb.on_step_end(self, last)
        if self.logger.wants("debug"):
            self.logger.metrics(self.global_step, dict(last), "train_schritt", kind="debug")
        if self.global_step % self.logger.every == 0 or self.global_step == 1:
            avg = mean_metrics(running)                                  # eine Synchronisation für alle Werte
            gn = getattr(self, "_last_grad_norm", None)
            extra: dict[str, float] = {}
            if lc.log_lr:
                extra["lr"] = lr
                if min(lrs) != lr:
                    extra["lr_min"] = min(lrs)
            if gn is not None and lc.log_grad_norm:
                extra["grad_norm"] = gn
            elapsed = max(1e-9, time.time() - self._seen[2])
            if lc.log_throughput:
                extra["beispiele_pro_s"] = self._seen[0] / elapsed
                if self._seen[1]:
                    extra["tokens_pro_s"] = self._seen[1] / elapsed
            if lc.log_memory:
                extra.update(memory_now())
            self._seen = [0, 0, time.time()]
            parts = [f"{k}={v:.4g}" for k, v in avg.items()]
            if gn is not None:
                parts.append(f"grad_norm={gn:.3g}")
            line = f"  Schritt {self.global_step:>6}/{self.total_steps}  " + "  ".join(parts) + \
                f"  lr={lr:.3g}  ({time.time() - start:.0f} s)"
            if self.logger.wants("detail"):
                line += "  " + "  ".join(f"{k}={v:.4g}" for k, v in extra.items()
                                          if k not in ("lr", "grad_norm"))
            self.log(line, "fortschritt")
            self.logger.metrics(self.global_step, {**avg, **extra}, "train")
            self.history.append({"step": self.global_step, "epoch": self.epoch, "lr": lr, **avg})
            running.clear()
        if val_loader is not None and c.eval_every_steps and self.global_step % c.eval_every_steps == 0:
            self._run_eval(val_loader)

    def _run_eval(self, loader: Any) -> dict[str, Any]:
        swapped = self._opt_eval()               # Callbacks (bestes Modell, Checkpoints) sehen die ausgewerteten Gewichte
        try:
            return self._run_eval_inner(loader)
        finally:
            self._opt_restore(swapped)

    def _run_eval_inner(self, loader: Any) -> dict[str, Any]:
        metrics = self.evaluate(loader)
        self.log("  Validierung: " + "  ".join(f"{k}={v:.4g}" for k, v in metrics.items()), "eval")
        self.logger.metrics(self.global_step, metrics, "eval", kind="eval")
        self.history.append({"step": self.global_step, "epoch": self.epoch, **metrics})
        for sched in self.schedulers.values():
            if hasattr(sched, "observe"):
                sched.observe(metrics)
        for cb in self.callbacks:
            cb.on_eval_end(self, metrics)
        return metrics

    @torch.no_grad()
    def evaluate(self, data: Any, prefix: str = "val_") -> dict[str, float]:
        """Evaluierung (EMA-Gewichte, falls aktiviert). Werte mit Präfix ``val_`` (``Project.test``: ``test_``).

        Neben den Werten des Paradigmas (Verlust …) werden die Metriken aus ``training.metrics`` (leer +
        ``auto_metrics`` = passende Auswahl je Aufgabe) über **alle** Beispiele berechnet.
        """
        from .metrics import Collector

        c = self.cfg
        bs = c.eval_batch_size or c.batch_size
        if c.eval_max_batches and not isinstance(data, torch.utils.data.DataLoader):
            ds = as_dataset(data)                    # feste Zufallsauswahl statt immer der ersten Batches
            n = min(len(ds), c.eval_max_batches * bs)
            if n < len(ds):
                pick = torch.randperm(len(ds), generator=torch.Generator().manual_seed(c.seed or 0))[:n]
                data = torch.utils.data.Subset(ds, sorted(pick.tolist()))
        loader = data if isinstance(data, torch.utils.data.DataLoader) else make_loader(data, bs, False)
        was = self.model.training
        self.model.eval()
        swapped = self._opt_eval()               # Schedule-Free: mit den gemittelten Gewichten auswerten
        ctx = self.ema.applied(self.model) if (self.ema is not None and c.ema.use_for_eval) else contextlib.nullcontext()
        sums: dict[str, Any] = defaultdict(float)
        weights: dict[str, Any] = defaultdict(float)
        count = 0
        wants = bool(c.metrics) or c.auto_metrics
        self._collector = Collector(c.metric_max_samples) if wants else None
        with ctx:
            for i, batch in enumerate(loader):
                if c.eval_max_batches and i >= c.eval_max_batches:
                    break
                batch = self._cast(to_device(batch, self.device))
                n = _batch_size(batch)
                try:
                    with self.autocast():
                        m = self.paradigm.validation_step(self, batch)
                except DIAGNOSE_TYPES as exc:
                    # Wie beim ersten Trainingsschritt: die erste Auswertung scheitert an einer unpassenden
                    # Zusammenstellung (z. B. andere Form der Validierungsdaten) → verständliche Meldung.
                    if self._first_eval_done or isinstance(exc, KIBaukastenError) or is_oom(exc):
                        raise
                    code, paths = diagnosis_code(str(exc))
                    raise CompositionError(first_step_diagnosis(self, batch, exc).replace(
                        "Der erste Trainingsschritt", "Die erste Auswertung"), code, paths) from exc
                self._first_eval_done = True
                tokens = m.pop("_weight", None) if isinstance(m, dict) else None
                if tokens is not None:                # tokengewichtet: lange Beispiele zählen so viel wie ihre Tokens
                    n = tokens.float() if isinstance(tokens, torch.Tensor) else float(tokens)
                for k, v in m.items():
                    if isinstance(v, torch.Tensor):
                        v = v.detach().float()
                        weights[k] = weights[k] + torch.isfinite(v).float() * n
                        sums[k] = sums[k] + torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) * n
                    elif isinstance(v, (int, float)) and math.isfinite(v):
                        sums[k] = sums[k] + float(v) * n
                        weights[k] = weights[k] + n
                count += n
        if was:
            self._train_mode()
            self._opt_restore(swapped)
        out = {}
        for k, total in sums.items():                       # wenige Synchronisationen am Ende statt je Batch
            w = float(weights[k])
            if w > 0:
                out[f"{prefix}{k}"] = float(total) / w
        collector, self._collector = self._collector, None
        self.last_collector = collector
        if collector is not None:
            if self.target_inverse is not None and collector.task == "regression" and collector.preds:
                pairs = [self.target_inverse(p, t) for p, t in zip(collector.preds, collector.targets)]
                collector.preds, collector.targets = [p for p, _ in pairs], [t for _, t in pairs]
            skipped: list[str] = []
            out.update(collector.metrics(list(c.metrics), c.auto_metrics, prefix, skipped))
            for name in skipped:
                if name not in self._warned_metrics:
                    self._warned_metrics.add(name)
                    self.log(f"⚠ Metrik '{name}' passt nicht zur Aufgabe ({collector.task}) – weggelassen.", "warnung")
        return out

    # ===================================================================== Wächter, Zufall, Endgewichte
    def _check_stalled(self, stalled: int) -> None:
        """Abbruch, wenn über viele Batches kein Schritt mehr gelingt (sonst liefe ``max_steps`` endlos)."""
        limit = self.cfg.max_skipped_steps
        if limit is None or stalled < limit * self.accumulation:
            return
        nan0, spikes0 = self._progress_mark
        self.stop_reason = "nan"
        raise TrainingError(
            f"Training hängt: {stalled} Batches ohne erfolgreichen Schritt (seit Schritt {self.global_step}; "
            f"wegen NaN/Inf übersprungen: {self.skipped_steps - nan0}, Verlust-Spitzen: {self.loss_spikes - spikes0}). "
            f"Tipps: Lernrate senken, gradient_clipping einschalten, bf16 statt fp16, Daten auf NaN prüfen "
            f"(project.data_check()). Grenze: training.max_skipped_steps = {limit}.")

    def _check_time(self, start: float) -> None:
        limit = self.cfg.max_minutes
        if limit is not None and not self.should_stop and (time.time() - start) / 60 > limit:
            self.log(f"Zeitlimit von {limit:g} Minuten erreicht – Training wird beendet (training.max_minutes).")
            self.should_stop = True
            self.stop_reason = "time_limit"

    # ---- Optimierer mit Mittelung (Schedule-Free): Training läuft auf y, Auswertung/Export auf dem Mittelwert x
    def _averaging_optimizers(self) -> list[Any]:
        return [o for o in self.optimizers.values()
                if hasattr(o, "param_groups") and callable(getattr(o, "eval", None)) and callable(getattr(o, "train", None))]

    def _opt_eval(self) -> list[Any]:
        """Setzt die gemittelten Gewichte ein → die Optimierer, die dabei tatsächlich umgeschaltet wurden."""
        changed = [o for o in self._averaging_optimizers() if o.param_groups[0].get("train_mode", False)]
        for o in changed:
            o.eval()
        return changed

    @staticmethod
    def _opt_restore(changed: list[Any]) -> None:
        for o in changed:
            o.train()

    def _train_mode(self) -> None:
        """Trainingsmodus – BatchNorm mit eingefrorenen Gewichten bleibt im Auswertungsmodus (``frozen_norms_eval``)."""
        self.model.train()
        if not self.cfg.frozen_norms_eval:
            return
        for m in self.model.modules():
            if isinstance(m, nn.modules.batchnorm._NormBase):
                own = list(m.parameters(recurse=False))
                if own and not any(p.requires_grad for p in own):
                    m.eval()

    def rng_snapshot(self) -> dict[str, Any]:
        cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None
        return {"torch": torch.get_rng_state(), "cuda": cuda}

    def _set_rng(self, state: dict[str, Any]) -> None:
        if state.get("torch") is not None:
            torch.set_rng_state(state["torch"].cpu())
        if state.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
        if state.get("python") is not None:
            random.setstate(_as_tuple(state["python"]))
        if state.get("numpy") is not None:
            try:
                import numpy as np

                n = state["numpy"]
                np.random.set_state((n["name"], np.array(n["keys"], dtype=np.uint32), n["pos"], n["has_gauss"],
                                     n["cached"]))
            except ImportError:
                pass

    @contextlib.contextmanager
    def rng_replay(self, snapshot: dict[str, Any] | None) -> Iterator[None]:
        """Kontext: Zufall wie zum Zeitpunkt von ``snapshot`` (SAM: zweiter Durchlauf mit denselben Masken)."""
        if snapshot is None:
            yield
            return
        now = self.rng_snapshot()
        self._set_rng(snapshot)
        try:
            yield
        finally:
            self._set_rng(now)

    def _full_rng(self) -> dict[str, Any]:
        state = self.rng_snapshot()
        state["python"] = random.getstate()
        try:
            import numpy as np

            name, keys, pos, has_gauss, cached = np.random.get_state()
            state["numpy"] = {"name": name, "keys": [int(k) for k in keys], "pos": int(pos),
                              "has_gauss": int(has_gauss), "cached": float(cached)}
        except ImportError:
            pass
        return state

    def _final_candidates(self) -> dict[str, bool]:
        c = self.cfg
        return {
            "beste": any(getattr(cb, "final_kind", None) == "beste" and cb.final_available() for cb in self.callbacks),
            "swa": any(getattr(cb, "final_kind", None) == "swa" and cb.final_available() for cb in self.callbacks),
            "ema": bool(self.ema is not None and c.ema.apply_at_end and self.ema.updates),
            "letzte": True,
        }

    def _announce_final_weights(self) -> None:
        swa = any(getattr(cb, "final_kind", None) == "swa" and cb.a.apply_at_end for cb in self.callbacks)
        best = any(getattr(cb, "final_kind", None) == "beste" and cb.a.restore_best for cb in self.callbacks)
        ema = self.ema is not None and self.cfg.ema.apply_at_end
        if swa and (best or ema) and self.cfg.final_weights == "auto":
            self.log("ℹ Mehrere Verfahren bestimmen die Endgewichte (" + ", ".join(
                n for n, on in (("Early Stopping", best), ("SWA", swa), ("EMA", ema)) if on) + ") – es gilt die "
                "Rangfolge beste > SWA > EMA > letzte (training.final_weights).", "warnung")

    def _resolve_final_weights(self) -> str:
        have = self._final_candidates()
        choice = self.cfg.final_weights
        if choice != "auto":
            if have.get(choice):
                return choice
            self.log(f"⚠ training.final_weights = '{choice}' nicht verfügbar – Rangfolge 'auto' gilt.", "warnung")
        return next(k for k in ("beste", "swa", "ema", "letzte") if have[k])

    # ===================================================================== Checkpoints
    def save_checkpoint(self, path: str | Path, **meta: Any) -> Path:
        """Speichert den **vollständigen** Trainingszustand – atomar (nie halb geschrieben) und mit Prüfsumme im
        Manifest des Ordners. Im verteilten Training schreibt nur Prozess 0.

        Enthalten: Modell, Optimierer, Zeitpläne, Scaler, EMA, Schritt/Epoche/Verlauf, Zufallszustände (Torch, CUDA,
        Python, NumPy), Datenposition (Fortsetzen mitten in der Epoche), Lookahead/Grokfast, Callback-Zustände,
        Zähler des Spike-Schutzes und Versionsstempel.
        """
        from ..core.safeio import atomic_save, register

        path = Path(path)
        for opt in self.optimizers.values():
            self.dist.consolidate(opt)          # ZeRO-1: Optimierer-Teile einsammeln (alle Prozesse)
        model_state = self.dist.model_state(getattr(self.model, "_orig_mod", self.model))
        if not self.dist.main:
            return path
        names = {id(p): n for n, p in self.model.named_parameters()}
        state = {
            "kind": CHECKPOINT_KIND,
            "format": 2,
            "model": model_state,
            "optimizers": {k: o.state_dict() for k, o in self.optimizers.items()},
            "schedulers": {k: s.state_dict() for k, s in self.schedulers.items()},
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "global_step": self.global_step,
            "epoch": self.epoch,
            "history": self.history,
            "training_config": self.cfg.to_dict(),
            "rng": self._full_rng(),
            "data": {"epoch_rng": getattr(self, "_epoch_rng", None), "batch_in_epoch": getattr(self, "_batch_in_epoch", 0),
                     "split": self._split},
            "extras": {"masters": {names[i]: t for i, t in self._masters.items() if i in names},
                       "lookahead": {names[i]: t for i, t in self._slow.items() if i in names},
                       "grokfast": {names[i]: t for i, t in self._grok.items() if i in names},
                       "la_count": dict(self._la_count),
                       "counters": {"skipped_steps": self.skipped_steps, "loss_spikes": self.loss_spikes,
                                    "loss_ema": self._loss_ema, "guard_steps": self._guard_steps},
                       "live": dict(self.live), "adjustments": list(self.adjustments)},
            "callbacks": {f"{i}:{type(cb).__name__}": cb.state_dict() for i, cb in enumerate(self.callbacks)
                          if hasattr(cb, "state_dict")},
            "versions": _versions(),
        }
        sha = atomic_save(state, path)
        register(path, sha, kind=meta.pop("kind", "checkpoint"), step=self.global_step, epoch=self.epoch,
                 run=self.run_name, **meta)
        return path

    def _resume_candidates(self, value: str) -> list[Path]:
        """``auto`` = gültige Stände aus den Manifesten der Checkpoint-Ordner, neuester Schritt zuerst (ältere
        Ordner ohne Manifest: neueste ``*.pt``)."""
        from ..core.safeio import read_manifest, valid_entries

        if value != "auto":
            path = Path(value)
            if not path.exists():
                raise TrainingError(f"resume_from: Datei '{value}' nicht gefunden.")
            return [path]
        dirs = {Path(getattr(getattr(cb, "a", None), "directory", "")) for cb in self.callbacks
                if hasattr(getattr(cb, "a", None), "directory")} or {Path("checkpoints")}
        found: list[tuple[int, float, Path]] = []
        for d in dirs:
            if not d.is_dir():
                continue
            listed = read_manifest(d)["entries"]
            valid = valid_entries(d)
            if len(valid) < len(listed):
                self.log(f"⚠ resume_from: {len(listed) - len(valid)} Checkpoint(s) in {d} fehlen oder sind beschädigt "
                         f"(Prüfsumme) – übersprungen.", "warnung")
            if listed:
                found += [(e.get("step", -1), e.get("time", 0.0), f) for f, e in valid]
            else:
                found += [(-1, f.stat().st_mtime, f) for f in d.glob("*.pt")]
        return [f for _, _, f in sorted(found, key=lambda t: (t[0], t[1]), reverse=True)]

    def _resume(self, value: str) -> None:
        for path in self._resume_candidates(value):
            try:
                self.load_checkpoint(path)
            except Exception as exc:  # noqa: BLE001 - beschädigt/fremd → nächsten gültigen Stand versuchen
                if value != "auto":
                    raise
                self.log(f"⚠ resume_from: {path} nicht ladbar ({type(exc).__name__}: {str(exc)[:120]}) – nehme den "
                         f"vorherigen Stand.", "warnung")
                continue
            self.log(f"↻ Fortgesetzt aus {path} (Schritt {self.global_step}, Epoche {self.epoch}).")
            return
        self.log("ℹ resume_from: kein gültiger Checkpoint gefunden – Training startet neu.", "warnung")

    def load_checkpoint(self, path: str | Path, model_only: bool = False, allow_pickle: bool = False) -> dict:
        """Lädt einen Checkpoint ohne Codeausführung (``weights_only``); ``allow_pickle=True`` nur bei Dateien aus
        vertrauenswürdiger Quelle, die beliebige Python-Objekte enthalten."""
        from ..core.safeio import safe_load

        state = safe_load(path, map_location="cpu", allow_pickle=allow_pickle, what="Checkpoint")
        if not isinstance(state, dict) or "model" not in state:
            raise TrainingError(f"'{path}' ist kein Trainer-Checkpoint.")
        target = self.dist.unwrap(getattr(self.model, "_orig_mod", self.model))
        target.load_state_dict(state["model"])
        if model_only:
            return state
        for k, o in self.optimizers.items():
            if k in state.get("optimizers", {}):
                o.load_state_dict(state["optimizers"][k])
        if state.get("schedulers"):
            if not self.schedulers:
                self._build_schedulers(max(1, self.cfg.max_steps or 1))
            for k, s in self.schedulers.items():
                if k in state["schedulers"]:
                    s.load_state_dict(state["schedulers"][k])
        if self.scaler is not None and state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])
        if self.ema is not None and state.get("ema"):
            ema = dict(state["ema"])
            for key in ("shadow", "buffers"):
                if key in ema:
                    ema[key] = {n: t.to(self.device) for n, t in ema[key].items()}
            self.ema.load_state_dict(ema)
        self.global_step = state.get("global_step", 0)
        self.epoch = state.get("epoch", 0)
        self.history = state.get("history", [])
        params = dict(self.model.named_parameters())
        extras = state.get("extras") or {}
        self._masters = {id(params[n]): t.to(params[n].device) for n, t in extras.get("masters", {}).items() if n in params}
        self._slow = {id(params[n]): t.to(params[n].device) for n, t in extras.get("lookahead", {}).items() if n in params}
        self._grok = {id(params[n]): t.to(params[n].device) for n, t in extras.get("grokfast", {}).items() if n in params}
        self._la_count.update(extras.get("la_count", {}))
        counters = extras.get("counters") or {}
        self.skipped_steps = counters.get("skipped_steps", self.skipped_steps)
        self.loss_spikes = counters.get("loss_spikes", self.loss_spikes)
        self._loss_ema = counters.get("loss_ema", self._loss_ema)
        self._guard_steps = counters.get("guard_steps", self._guard_steps)
        self.live.update(extras.get("live") or {})
        self.adjustments = list(extras.get("adjustments") or self.adjustments)
        saved_cbs = state.get("callbacks") or {}
        for i, cb in enumerate(self.callbacks):
            key = f"{i}:{type(cb).__name__}"
            if key in saved_cbs and hasattr(cb, "load_state_dict"):
                cb.load_state_dict(saved_cbs[key])
        data = state.get("data") or {}
        self._split = max(self._split, int(data.get("split", 1)))
        if data.get("epoch_rng") is not None:     # mitten in der Epoche fortsetzen (fit überspringt den Rest)
            self._resume_data = {"epoch_rng": data["epoch_rng"], "batch_in_epoch": data.get("batch_in_epoch", 0),
                                 "rng": state.get("rng")}
        elif state.get("rng") is not None:
            self._set_rng(state["rng"])
        return state


CHECKPOINT_KIND = "ki_baukasten.trainer_checkpoint"
_FINAL_TEXT = {"beste": "beste bewertete Gewichte (Early Stopping)", "swa": "SWA-Mittel", "ema": "EMA-Gewichte",
               "letzte": "Gewichte nach dem letzten Schritt"}


def _versions() -> dict[str, str]:
    import platform

    from .. import __version__

    return {"ki_baukasten": str(__version__), "torch": str(torch.__version__), "python": platform.python_version()}


def _as_tuple(obj: Any) -> Any:
    """Python-Zufallszustand nach dem Laden wieder als (verschachteltes) Tupel."""
    if isinstance(obj, (list, tuple)):
        return tuple(_as_tuple(v) for v in obj)
    return obj


def _to_cpu(obj: Any) -> Any:
    """Alle Tensoren eines (verschachtelten) Zustands als Kopie auf die CPU."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def _balanced_sampler(ds: Any, seed: int) -> Any:
    """``WeightedRandomSampler`` mit Gewicht 1/Häufigkeit der Klasse (oder ``None`` ohne Klassen-Ziele)."""
    from torch.utils.data import WeightedRandomSampler

    from .data_utils import class_labels

    targets = class_labels(ds)
    if targets is None:
        return None
    counts = torch.bincount(targets.long().clamp_min(0))
    weights = 1.0 / counts.clamp_min(1).float()[targets.long().clamp_min(0)]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True,
                                 generator=torch.Generator().manual_seed(seed))


def _batch_size(batch: Any) -> int:
    if isinstance(batch, torch.Tensor):
        return batch.shape[0] if batch.dim() else 1
    if isinstance(batch, dict):
        for v in batch.values():
            n = _batch_size(v)
            if n:
                return n
    if isinstance(batch, (list, tuple)) and batch:
        return _batch_size(batch[0])
    return 1


class LazyMetrics(dict):
    """dict, dessen Tensor-Werte erst beim Lesen zu Zahlen werden (spart eine GPU-Synchronisation je Schritt,
    solange niemand die Werte braucht – z. B. ein CSV-Logger liest nur alle n Schritte)."""

    def __getitem__(self, key: str) -> Any:
        v = super().__getitem__(key)
        if isinstance(v, torch.Tensor):
            v = float(v)
            super().__setitem__(key, v)
        return v

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self else default

    def items(self):  # type: ignore[override]
        return [(k, self[k]) for k in self.keys()]

    def values(self):  # type: ignore[override]
        return [self[k] for k in self.keys()]

    def __iter__(self):
        return iter(list(self.keys()))

    def copy(self) -> dict:
        return dict(self.items())


def mean_metrics(running: dict[str, list[Any]], as_tensor: bool = False) -> dict[str, Any]:
    """Mittelwerte gesammelter Kennzahlen (nur endliche Werte). Tensor-Werte werden auf dem Gerät gemittelt und
    mit **einer** Synchronisation umgewandelt (``as_tensor=True``: ohne Umwandlung)."""
    out: dict[str, Any] = {}
    keys, means = [], []
    for k, vals in running.items():
        tensors = [v for v in vals if isinstance(v, torch.Tensor)]
        floats = [float(v) for v in vals if not isinstance(v, torch.Tensor) and math.isfinite(float(v))]
        if tensors:
            dev = tensors[0].device
            t = torch.stack([x.detach().float().reshape(()).to(dev) for x in tensors])
            ok = torch.isfinite(t)
            total = torch.where(ok, t, torch.zeros_like(t)).sum() + sum(floats)
            n = ok.sum() + len(floats)
            mean = torch.where(n > 0, total / n.clamp_min(1), torch.full_like(total, float("nan")))
            keys.append(k)
            means.append(mean)
        elif floats:
            out[k] = sum(floats) / len(floats)
    if means:
        if as_tensor:
            out.update(zip(keys, means))
        else:
            dev = means[0].device
            values = torch.stack([m.to(dev) for m in means]).tolist()
            out.update({k: v for k, v in zip(keys, values) if math.isfinite(v)})
    return out
