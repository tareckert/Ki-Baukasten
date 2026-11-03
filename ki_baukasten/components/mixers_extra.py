"""
ki_baukasten.components.mixers_extra
====================================

Weitere Sequenz-Mixer (Registry ``sequence_mixer``) – frei pro Schicht mischbar
(``layer_overrides``) wie ``attention``, ``ssm`` oder ``conv``.

================  ================================================================================================
Mixer             Idee
================  ================================================================================================
``diff_attention``  **Differential Attention** (Ye et al. 2024): Differenz zweier Softmax-Attentionen — das
                  gemeinsame „Rauschen“ hebt sich auf, Aufmerksamkeit konzentriert sich auf Relevantes. Cache: KV.
``retention``     **RetNet-Retention** (Sun et al. 2023): exponentiell abklingendes Gedächtnis pro Kopf. Training
                  chunkweise-parallel, Generierung rekurrent mit **konstantem** Speicher (ein Zustand je Kopf).
``hyena``         **Hyena** (Poli et al. 2023): lange Faltung über die ganze Sequenz (per FFT, O(T log T)) mit
                  implizit durch ein kleines Netz erzeugten Filtern; ersetzt Attention ohne T×T-Matrix.
================  ================================================================================================
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..core import BaseConfig, Level, Param, T
from .attention import MaskInfo, SoftmaxKernel, SoftmaxKernelConfig
from .mixers import MIXERS, _mask_padding
from .normalization import build_norm

R = MIXERS.register


# ===========================================================================
# Differential Attention
# ===========================================================================

class DiffAttentionConfig(BaseConfig):
    __title__ = "Differential Attention"
    __tooltip__ = T(
        "Attention als Differenz zweier Softmax-Karten: A = softmax(Q₁K₁ᵀ) − λ·softmax(Q₂K₂ᵀ).",
        "Unterdrückt Aufmerksamkeits-„Rauschen“ auf irrelevante Positionen; Modelle werden robuster bei langem Kontext.",
        "Sprachmodelle mit langem Kontext, Retrieval-Aufgaben, Halluzinations-empfindliche Anwendungen.",
    )
    num_heads = Param(4, min=1, tooltip=T("Anzahl Köpfe.", "Je Kopf werden zwei Attention-Karten berechnet.", "4–16."))
    num_kv_heads = Param(None, type=int, min=1, tooltip=T(
        "Anzahl Key/Value-Köpfe (None = wie num_heads).", "Weniger = kleiner KV-Cache (Grouped-Query).", "num_heads/2."),
        level=Level.ADVANCED)
    head_dim = Param(None, type=int, min=2, tooltip=T(
        "Breite der Query/Key-Köpfe (None = d_model / (2·num_heads)). Die Value-Köpfe sind doppelt so breit.",
        "Hält die Parameterzahl auf dem Niveau einer gewöhnlichen Attention.", "Automatisch."), level=Level.EXPERT)
    lambda_init = Param(0.8, min=0.0, max=1.0, tooltip=T(
        "Startwert von λ (Gewicht der abzuziehenden Karte). Das Original wächst mit der Schichttiefe von 0.2 auf 0.8.",
        "Kleiner Start = zunächst fast gewöhnliche Attention.", "0.8 (tiefe Schichten), 0.2–0.5 (erste Schichten)."))
    dropout = Param(0.0, min=0.0, max=1.0, tooltip=T("Dropout auf die Attention-Gewichte.", "Regularisierung.", "0."),
                    group="Regularisierung")
    window_size = Param(None, type=int, min=1, tooltip=T("Gleitendes Fenster (nur die letzten n Positionen).",
                                                         "Lokale Attention.", "Sehr lange Sequenzen."), level=Level.ADVANCED)
    qkv_bias = Param(False, tooltip=T("Bias in den Projektionen.", "Verschiebung.", "aus."), level=Level.EXPERT)


class DiffAttentionMixer(nn.Module):
    supports_cache = True
    croppable_cache = True

    def __init__(self, d_model: int, cfg: DiffAttentionConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.num_heads
        Hkv = cfg.num_kv_heads or H
        if H % Hkv:
            raise ValueError("num_heads muss ein Vielfaches von num_kv_heads sein.")
        hd = cfg.head_dim or d_model // (2 * H)
        if hd < 1 or (cfg.head_dim is None and d_model % (2 * H)):
            raise ValueError(f"d_model ({d_model}) muss durch 2·num_heads ({2 * H}) teilbar sein – head_dim setzen.")
        self.H, self.Hkv, self.hd = H, Hkv, hd
        self.q_proj = nn.Linear(d_model, 2 * H * hd, bias=cfg.qkv_bias)
        self.k_proj = nn.Linear(d_model, 2 * Hkv * hd, bias=cfg.qkv_bias)
        self.v_proj = nn.Linear(d_model, Hkv * 2 * hd, bias=cfg.qkv_bias)
        self.o_proj = nn.Linear(H * 2 * hd, d_model, bias=False)
        self.lambda_q1 = nn.Parameter(torch.randn(hd) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(hd) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(hd) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(hd) * 0.1)
        self.sub_norm = build_norm("rmsnorm", 2 * hd)
        self.kernel = SoftmaxKernel(SoftmaxKernelConfig())
        self.scale = 1.0 / math.sqrt(hd)

    def _lambda(self) -> torch.Tensor:
        a = torch.exp((self.lambda_q1 * self.lambda_k1).sum().float())
        b = torch.exp((self.lambda_q2 * self.lambda_k2).sum().float())
        return a - b + self.cfg.lambda_init

    def forward(self, x, key_padding_mask=None, positional=None, positions=None, causal=False, cache=None):
        B, Tq, _ = x.shape
        H, Hkv, hd = self.H, self.Hkv, self.hd
        if positions is None:
            positions = torch.arange(Tq, device=x.device)
        q = self.q_proj(x).view(B, Tq, 2, H, hd).permute(2, 0, 3, 1, 4)           # [2, B, H, T, hd]
        k = self.k_proj(x).view(B, Tq, 2, Hkv, hd).permute(2, 0, 3, 1, 4)
        v = self.v_proj(x).view(B, Tq, Hkv, 2 * hd).transpose(1, 2)               # [B, Hkv, T, 2hd]
        q1, q2, k1, k2 = q[0], q[1], k[0], k[1]
        if positional is not None:
            q1, k1 = positional.rotate(q1, k1, positions)
            q2, k2 = positional.rotate(q2, k2, positions)
        if cache is not None:
            k1 = cache.append("k1", k1, dim=2)
            k2 = cache.append("k2", k2, dim=2)
            v = cache.append("v", v, dim=2)
            key_padding_mask = cache.append_mask(key_padding_mask, B, Tq, x.device)
        S = k1.shape[2]
        if Hkv != H:
            rep = H // Hkv
            k1, k2, v = (t.repeat_interleave(rep, dim=1) for t in (k1, k2, v))
        masks = MaskInfo(Tq, S, bool(causal), self.cfg.window_size, key_padding_mask, x.device)
        bias = positional.bias(Tq, S, H, x.device, bool(causal)) if positional is not None else None
        p = self.cfg.dropout if self.training else 0.0
        o1 = self.kernel(q1, k1, v, masks=masks, bias=bias, scale=self.scale, dropout_p=p)
        o2 = self.kernel(q2, k2, v, masks=masks, bias=bias, scale=self.scale, dropout_p=p)
        lam = self._lambda().to(o1.dtype)
        out = self.sub_norm(o1 - lam * o2) * (1.0 - self.cfg.lambda_init)
        return self.o_proj(out.transpose(1, 2).reshape(B, Tq, H * 2 * hd))


R("diff_attention", lambda a, d_model: DiffAttentionMixer(d_model, a), config=DiffAttentionConfig,
  aliases=("differential_attention", "diff"), level=Level.ADVANCED, tooltip=T(
      "Differential Attention: Differenz zweier Softmax-Attention-Karten.",
      "Weniger Aufmerksamkeit auf Irrelevantes, robuster bei langem Kontext; KV-Cache wie gewöhnliche Attention.",
      "Sprachmodelle, Retrieval, lange Kontexte."))


# ===========================================================================
# Retention (RetNet)
# ===========================================================================

class RetentionConfig(BaseConfig):
    __title__ = "Retention (RetNet)"
    __tooltip__ = T(
        "Multi-Scale-Retention: Gedächtnis, das mit festen Raten pro Kopf exponentiell vergisst.",
        "Training paralleler als eine RNN, Generierung mit konstantem Speicher (Zustand statt wachsendem KV-Cache).",
        "Lange Generierungen auf knappem Speicher; Alternative zu Attention/Mamba mit einfacher Rechnung.",
    )
    num_heads = Param(4, min=1, tooltip=T("Anzahl Köpfe (jeder mit eigener Vergessensrate).", "Verschiedene Zeitskalen.", "4–16."))
    key_dim_ratio = Param(1.0, min=0.1, tooltip=T(
        "Breite von Query/Key relativ zu d_model (Value ist d_model·value_dim_ratio).", "Kleiner = kleinerer Zustand.",
        "1.0 (RetNet: 0.5)."), level=Level.ADVANCED)
    value_dim_ratio = Param(1.0, min=0.1, tooltip=T("Breite der Values relativ zu d_model.", "Kapazität des Zustands.",
                                                     "1.0 (RetNet: 2.0)."), level=Level.ADVANCED)
    gamma_start = Param(5.0, tooltip=T(
        "Vergessensrate des langsamsten Kopfes: γ = 1 − 2^(−gamma_start − Kopfindex).",
        "Größer = längeres Gedächtnis des ersten Kopfes.", "5 (RetNet)."), level=Level.EXPERT)
    gamma_step = Param(1.0, min=0.0, tooltip=T("Abstand der Exponenten zwischen den Köpfen.", "Verteilung der Zeitskalen.", "1."),
                       level=Level.EXPERT)
    chunk_size = Param(64, min=1, tooltip=T(
        "Länge der parallel gerechneten Blöcke (Training/Prefill); dazwischen läuft der Zustand weiter.",
        "Größer = schneller auf GPU, mehr Speicher (Chunk²); Ergebnis ist identisch.", "64–256."),
        level=Level.ADVANCED, group="Speicher & Geschwindigkeit")
    gate = Param(True, tooltip=T("Swish-Gate auf die Ausgabe (wie im Original).", "Zusätzliche Ausdrucksstärke.", "an."),
                 level=Level.ADVANCED)
    bidirectional = Param(False, tooltip=T("Auch rückwärts lesen, wenn nicht kausal (Encoder).", "Kontext von beiden Seiten.",
                                           "Klassifikation, Tagging."), level=Level.ADVANCED)


class RetentionMixer(nn.Module):
    supports_cache = True

    def __init__(self, d_model: int, cfg: RetentionConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.num_heads
        dk_total = max(H, int(round(d_model * cfg.key_dim_ratio / H)) * H)
        dv_total = max(H, int(round(d_model * cfg.value_dim_ratio / H)) * H)
        self.H, self.dk, self.dv = H, dk_total // H, dv_total // H
        self.q_proj = nn.Linear(d_model, dk_total, bias=False)
        self.k_proj = nn.Linear(d_model, dk_total, bias=False)
        self.v_proj = nn.Linear(d_model, dv_total, bias=False)
        self.g_proj = nn.Linear(d_model, dv_total, bias=False) if cfg.gate else None
        self.o_proj = nn.Linear(dv_total, d_model, bias=False)
        self.norm = nn.GroupNorm(H, dv_total, eps=1e-5)                              # je Kopf normieren
        gamma = 1 - 2.0 ** (-cfg.gamma_start - cfg.gamma_step * torch.arange(H, dtype=torch.float32))
        self.register_buffer("log_gamma", gamma.log(), persistent=False)

    def _core(self, x: torch.Tensor, state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Kausale Retention über ``x`` ab Zustand ``state`` → (Ausgabe vor Norm/Gate, neuer Zustand)."""
        B, Tq, _ = x.shape
        H, dk, dv = self.H, self.dk, self.dv
        q = self.q_proj(x).view(B, Tq, H, dk).transpose(1, 2).float() / math.sqrt(dk)
        k = self.k_proj(x).view(B, Tq, H, dk).transpose(1, 2).float()
        v = self.v_proj(x).view(B, Tq, H, dv).transpose(1, 2).float()
        lg = self.log_gamma.float().view(1, H, 1, 1)
        S = state.float() if state is not None else q.new_zeros(B, H, dk, dv)
        outs = []
        C = self.cfg.chunk_size
        for s in range(0, Tq, C):
            qc, kc, vc = q[:, :, s:s + C], k[:, :, s:s + C], v[:, :, s:s + C]
            n = qc.shape[2]
            idx = torch.arange(n, device=x.device, dtype=torch.float32)
            # innerhalb des Blocks: D[i, j] = γ^(i−j) für j ≤ i
            decay = torch.exp(lg * (idx.view(1, 1, n, 1) - idx.view(1, 1, 1, n)))
            decay = decay * (idx.view(n, 1) >= idx.view(1, n)).to(decay.dtype)
            intra = (qc @ kc.transpose(-1, -2) * decay) @ vc
            # Beitrag des bisherigen Zustands: γ^(i+1) · q_i · S
            inter = (qc * torch.exp(lg * (idx.view(1, 1, n, 1) + 1))) @ S
            outs.append(intra + inter)
            # Zustand fortschreiben: S ← γ^n S + Σ_j γ^(n−1−j) k_jᵀ v_j
            w = torch.exp(lg * (n - 1 - idx.view(1, 1, n, 1)))
            S = torch.exp(lg * n) * S + (kc * w).transpose(-1, -2) @ vc
        out = torch.cat(outs, dim=2)                                                 # [B, H, T, dv]
        return out.transpose(1, 2).reshape(B, Tq, H * dv), S

    def _finish(self, out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        B, Tq, _ = out.shape
        out = self.norm(out.reshape(B * Tq, -1)).reshape(B, Tq, -1).to(x.dtype)
        if self.g_proj is not None:
            out = out * F.silu(self.g_proj(x))
        return self.o_proj(out)

    def forward(self, x, key_padding_mask=None, positional=None, positions=None, causal=False, cache=None):
        x = _mask_padding(x, key_padding_mask)
        if cache is not None and causal:
            out, cache["S"] = self._core(x, cache.get("S"))
            return self._finish(out, x)
        out, _ = self._core(x, None)
        if self.cfg.bidirectional and not causal:
            back, _ = self._core(x.flip(1), None)
            out = out + back.flip(1)
        return self._finish(out, x)


R("retention", lambda a, d_model: RetentionMixer(d_model, a), config=RetentionConfig, aliases=("retnet",),
  level=Level.ADVANCED, tooltip=T(
      "Retention (RetNet): exponentiell abklingendes Gedächtnis je Kopf.",
      "Parallel trainierbar, bei der Generierung nur ein fester Zustand statt wachsendem KV-Cache.",
      "Lange Generierungen auf knappem Speicher."))


# ===========================================================================
# Hyena
# ===========================================================================

class HyenaConfig(BaseConfig):
    __title__ = "Hyena"
    __tooltip__ = T(
        "Lange Faltung über die gesamte Sequenz mit implizit erzeugten Filtern (Hyena-Operator, Ordnung 2).",
        "Subquadratische Alternative zu Attention: Kosten O(T·log T) statt O(T²), ohne T×T-Matrix.",
        "Sehr lange Sequenzen (DNA, Audio, lange Dokumente), wenn Speicher knapp ist.",
    )
    order = Param(2, min=2, max=4, tooltip=T("Anzahl der multiplikativen Faltungsstufen.", "Mehr Stufen = ausdrucksstärker, teurer.",
                                             "2."))
    filter_hidden = Param(64, min=4, tooltip=T("Breite des kleinen Netzes, das die Filter erzeugt.", "Kapazität der Filterform.",
                                               "64."), level=Level.ADVANCED)
    pos_dim = Param(17, min=3, tooltip=T("Dimension der Positions-Einbettung der Filter (ungerade).", "Feinheit der Filterform.",
                                         "17."), level=Level.EXPERT)
    decay_fast = Param(0.3, min=0.0, tooltip=T("Schnellster Abklang des Filterfensters.", "Kurze Filter für lokale Muster.",
                                               "0.3."), level=Level.EXPERT)
    decay_slow = Param(1.5e-2, min=0.0, tooltip=T("Langsamster Abklang des Filterfensters.", "Lange Filter für Fernwirkung.",
                                                  "0.015."), level=Level.EXPERT)
    short_kernel = Param(3, min=1, tooltip=T("Kernel der kurzen Vorab-Faltung.", "Lokale Mischung vor der langen Faltung.", "3."),
                         level=Level.ADVANCED)
    dropout = Param(0.0, min=0.0, max=1.0, tooltip=T("Dropout auf das Ergebnis.", "Regularisierung.", "0."), group="Regularisierung")


class _Sin(nn.Module):
    def __init__(self, freq: float = 1.0):
        super().__init__()
        self.freq = nn.Parameter(torch.tensor(float(freq)))

    def forward(self, x):
        return torch.sin(self.freq * x)


class HyenaMixer(nn.Module):
    """Hyena-Operator: ``y = x_N ⊙ (h_N * ( … x_2 ⊙ (h_2 * (x_1 ⊙ (h_1 * v)))))`` mit kausalen langen Faltungen."""

    supports_cache = False                 # Faltung über die ganze Vergangenheit → Generierung rechnet neu

    def __init__(self, d_model: int, cfg: HyenaConfig):
        super().__init__()
        self.cfg, self.d, self.order = cfg, d_model, cfg.order
        n_proj = cfg.order + 1
        self.in_proj = nn.Linear(d_model, n_proj * d_model)
        self.short = nn.Conv1d(n_proj * d_model, n_proj * d_model, cfg.short_kernel, groups=n_proj * d_model,
                               padding=cfg.short_kernel - 1)
        self.out_proj = nn.Linear(d_model, d_model)
        pos = cfg.pos_dim if cfg.pos_dim % 2 else cfg.pos_dim + 1
        self.pos_dim = pos
        self.filter = nn.Sequential(nn.Linear(pos, cfg.filter_hidden), _Sin(), nn.Linear(cfg.filter_hidden, cfg.filter_hidden),
                                    _Sin(), nn.Linear(cfg.filter_hidden, d_model * (cfg.order)))
        self.bias = nn.Parameter(torch.randn(cfg.order, d_model) * 0.02)
        self.register_buffer("decay", torch.linspace(cfg.decay_slow, cfg.decay_fast, d_model).view(1, 1, d_model), persistent=False)
        self.drop = nn.Dropout(cfg.dropout)

    def _positions(self, T: int, device: torch.device) -> torch.Tensor:
        t = torch.linspace(0, 1, T, device=device).unsqueeze(-1)
        bands = (self.pos_dim - 1) // 2
        freqs = torch.arange(1, bands + 1, device=device, dtype=torch.float32).view(1, -1) * 2 * math.pi
        return torch.cat([t, torch.sin(freqs * t), torch.cos(freqs * t)], dim=-1)

    def _filters(self, T: int, device: torch.device) -> torch.Tensor:
        """Filter ``[order, T, D]`` mit exponentiellem Fenster."""
        h = self.filter(self._positions(T, device)).view(T, self.order, self.d).transpose(0, 1)
        t = torch.arange(T, device=device, dtype=torch.float32).view(1, T, 1)
        window = torch.exp(-t * self.decay.to(device))
        return h * window

    @staticmethod
    def _long_conv(u: torch.Tensor, h: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """Kausale Faltung per FFT: ``u`` ``[B, D, T]`` mit ``h`` ``[T, D]`` (+ Bias·u)."""
        T = u.shape[-1]
        n = 2 * T
        fu = torch.fft.rfft(u.float(), n=n)
        fh = torch.fft.rfft(h.float().transpose(0, 1), n=n)
        y = torch.fft.irfft(fu * fh.unsqueeze(0), n=n)[..., :T]
        return (y + u.float() * bias.float().view(1, -1, 1)).to(u.dtype)

    def forward(self, x, key_padding_mask=None, positional=None, positions=None, causal=False, cache=None):
        B, Tq, D = x.shape
        x = _mask_padding(x, key_padding_mask)
        z = self.in_proj(x).transpose(1, 2)                                          # [B, (order+1)·D, T]
        z = self.short(z)[..., :Tq]                                                  # kausal abgeschnitten
        parts = z.chunk(self.order + 1, dim=1)
        v, gates = parts[0], parts[1:]
        h = self._filters(Tq, x.device)
        if not causal:                                                               # nicht kausal: rückwärts addieren
            h_rev = h
        for i in range(self.order):
            v = gates[i] * self._long_conv(v, h[i], self.bias[i])
        out = self.out_proj(v.transpose(1, 2))
        if not causal:
            # Encoder-Variante: zusätzlich die zeitlich gespiegelte Faltung (Kontext von rechts)
            vr = parts[0].flip(-1)
            for i in range(self.order):
                vr = gates[i].flip(-1) * self._long_conv(vr, h_rev[i], self.bias[i])
            out = out + self.out_proj(vr.flip(-1).transpose(1, 2))
        return self.drop(out)


R("hyena", lambda a, d_model: HyenaMixer(d_model, a), config=HyenaConfig, level=Level.EXPERIMENTAL, tooltip=T(
    "Hyena: lange Faltung mit implizit erzeugten Filtern (FFT).", "Subquadratisch, keine T×T-Matrix – lange Sequenzen billiger.",
    "Sehr lange Sequenzen, Forschung. Kein Generierungs-Cache (rechnet neu)."))
