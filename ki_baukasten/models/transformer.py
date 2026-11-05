"""
ki_baukasten.models.transformer
===============================

Der Transformer in allen Ausprägungen – plus Mamba-artige und hybride Modelle.

Architekturen (``architecture``)
--------------------------------
* ``decoder_only``    – GPT/LLaMA-artig: kausal, generiert Text Token für Token.
* ``encoder_only``    – BERT/ViT-artig: bidirektional, für Klassifikation,
  Tagging, Embeddings.
* ``encoder_decoder`` – T5/Original-Transformer: Encoder liest die Eingabe,
  Decoder erzeugt die Ausgabe mit Cross-Attention (Übersetzung,
  Zusammenfassung, Sequenz-zu-Sequenz-Prognosen).

Eingabearten (``input_type``)
-----------------------------
* ``tokens``     – Ganzzahl-IDs (Text, diskrete Symbole) → Embedding-Tabelle
* ``continuous`` – Vektoren pro Zeitschritt (Zeitreihen, Sensoren) → lineare Projektion
* ``patches``    – Bilder ``[B, C, H, W]`` → Patch-Embedding (Vision Transformer)

Ein Block (``TransformerBlockConfig``)
--------------------------------------
::

    x ─┬─► Norm ─► Mixer (Attention/SSM/…) ─► Dropout ─► LayerScale ─► DropPath ─┐
       └──────────────────────────────────── skip ─────────────────────────────── + ─► …
                                    (optional Cross-Attention-Zweig)
    … ─┬─► Norm ─► FFN (MLP/GLU/MoE) ─► … ─┐
       └────────────── skip ─────────────── + ─► Ausgabe

Alles ist einstellbar: Mixer und FFN (Registries), Normalisierung und ihre
Position (pre/post/sandwich/none), parallele Zweige (GPT-J), Residual-
Skalierungen (DeepNet), LayerScale (CaiT), Stochastic Depth, Dropout.
Über ``layer_overrides`` kann **jede einzelne Schicht** abweichen – z. B.
andere Kopfzahl, Sliding Window nur in manchen Schichten, MoE nur jede zweite
Schicht oder SSM statt Attention (Hybrid).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..components.attention import AttentionConfig, MultiHeadAttention, masks_shared, shared_masks
from ..components.cache import KVCacheConfig, ModelCache, module_supports_cache
from ..components.layers import LAYERS, DropPath
from ..components.normalization import build_norm
from ..core import (ConfigError, BaseConfig, ComponentParam, Level, NestedParam, Param, T, resolve_layer_config,
                    validate_overrides)
from .base import MODELS, BaseModel, InitConfig, ModelConfig, mark_residual_projections


# ===========================================================================
# Block
# ===========================================================================

class TransformerBlockConfig(BaseConfig):
    __title__ = "Transformer-Block"
    __tooltip__ = T(
        "Bauplan eines Transformer-Blocks (Mixer + FFN mit Residualverbindungen).",
        "Gilt für alle Schichten; einzelne Schichten weichen über layer_overrides ab.",
        "Jede Transformer-Variante.",
    )

    mixer = ComponentParam("sequence_mixer", "attention", tooltip=T(
        "Mixer: tauscht Information zwischen Positionen aus (Attention, SSM, RNN, Faltung ...).",
        "Bestimmt Kosten und Reichweite; pro Schicht wählbar → Hybride.",
        "Standard: attention. Lange Sequenzen: ssm. Hybride über layer_overrides.",
        "Bei 'attention' liegen die Attention-Einstellungen direkt unter mixer.* (z. B. mixer.num_heads).",
    ))
    cross_attention = NestedParam(AttentionConfig, level=Level.ADVANCED, tooltip=T(
        "Cross-Attention der Decoder-Blöcke (nur encoder_decoder).",
        "Lässt den Decoder auf die Encoder-Ausgabe schauen.",
        "Übersetzung, Zusammenfassung, Seq2Seq.",
    ))
    ffn = ComponentParam("feedforward", "glu", tooltip=T(
        "Feed-Forward-Teil (mlp, glu/SwiGLU, moe, none).",
        "Positionsweise Verarbeitung – hier steckt die meiste Kapazität.",
        "glu (SwiGLU) ist moderner Standard; moe für sehr große Kapazität.",
    ))
    norm = ComponentParam("normalization", "rmsnorm", tooltip=T(
        "Normalisierung in den Residual-Zweigen.", "Stabilisiert das Training.", "rmsnorm (modern), layernorm (klassisch)."))
    norm_position = Param("pre", choices={
        "pre": "Norm vor dem Zweig (Pre-LN): stabil, Standard moderner Modelle",
        "post": "Norm nach der Addition (Post-LN, Original-Transformer): oft besser, aber instabil ohne Warmup",
        "sandwich": "Norm vor UND nach dem Zweig (Gemma 2, CogView): sehr stabil",
        "none": "keine Normalisierung (nur mit vorsichtiger Init/Skalierung)",
    }, tooltip=T(
        "Position der Normalisierung relativ zur Residualverbindung.",
        "Großer Einfluss auf Trainingsstabilität und Endqualität.",
        "pre für tiefe Modelle; post für kleine Modelle mit Warmup.",
    ), level=Level.ADVANCED)
    parallel = Param(False, tooltip=T(
        "Mixer und FFN parallel statt nacheinander (x + Mixer(n(x)) + FFN(n(x))).",
        "~15 % schneller bei großen Modellen, minimal andere Qualität.",
        "GPT-J, PaLM.",
    ), level=Level.ADVANCED)
    dropout = Param(0.0, min=0.0, max=1.0, tooltip=T(
        "Dropout auf die Ausgabe jedes Zweigs (Residual-Dropout).",
        "Regularisierung.", "Kleine Datensätze: 0.1; große LLMs: 0."), group="Regularisierung")
    drop_path = Param(0.0, min=0.0, max=1.0, tooltip=T(
        "Stochastic Depth: Wahrscheinlichkeit, einen ganzen Zweig auszulassen.",
        "Starke Regularisierung, besonders für Vision-Transformer.",
        "ViT/DeiT: 0.1–0.3 (mit linearem Anstieg über die Tiefe).",
    ), level=Level.ADVANCED, group="Regularisierung")
    layer_scale_init = Param(None, type=float, min=0.0, tooltip=T(
        "LayerScale: lernbarer Faktor pro Kanal auf jedem Zweig (Startwert; None = aus).",
        "Kleiner Start (1e-5…1e-1) lässt tiefe Netze zunächst wie flache trainieren.",
        "Sehr tiefe Transformer (CaiT, DINOv2).",
    ), level=Level.EXPERT)
    branch_scale = Param(1.0, tooltip=T(
        "Fester Faktor auf jeder Zweig-Ausgabe.", "Dämpft Residual-Beiträge in tiefen Netzen.",
        "Experimente; z. B. 1/√(2N)."), level=Level.EXPERT)
    skip_scale = Param(1.0, tooltip=T(
        "Fester Faktor auf dem Skip-Pfad (DeepNet: α > 1).",
        "Stärkerer Skip stabilisiert Post-LN-Netze mit hunderten Schichten.",
        "DeepNorm-Experimente.",
    ), level=Level.EXPERT)


class TransformerBlock(nn.Module):
    """Ein Block gemäß ``TransformerBlockConfig``."""

    def __init__(self, d_model: int, cfg: TransformerBlockConfig, cross: bool = False):
        super().__init__()
        self.cfg = cfg
        pos = cfg.norm_position

        def norm() -> nn.Module:
            return build_norm(cfg.norm, d_model) if pos != "none" else nn.Identity()

        def post_norm() -> nn.Module:
            return build_norm(cfg.norm, d_model) if pos == "sandwich" else nn.Identity()

        def scale() -> nn.Parameter | None:
            return nn.Parameter(torch.full((d_model,), cfg.layer_scale_init)) if cfg.layer_scale_init is not None else None

        self.mixer = cfg.mixer.build(d_model)
        self.ffn = cfg.ffn.build(d_model)
        self.norm1, self.norm1_post, self.ls1 = norm(), post_norm(), scale()
        self.norm2, self.norm2_post, self.ls2 = norm(), post_norm(), scale()
        self.cross = MultiHeadAttention(d_model, cfg.cross_attention) if cross else None
        if cross:
            self.norm_c, self.norm_c_post, self.ls_c = norm(), post_norm(), scale()
        self.drop = nn.Dropout(cfg.dropout)
        self.drop_path = DropPath(cfg.drop_path)
        mark_residual_projections(self)

    def _finish_branch(self, h: torch.Tensor, ls: nn.Parameter | None) -> torch.Tensor:
        h = self.drop(h)
        if ls is not None:
            h = h * ls
        h = self.drop_path(h)
        return h if self.cfg.branch_scale == 1.0 else h * self.cfg.branch_scale   # ×1 kostet nur Zeit

    def _skip(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.cfg.skip_scale == 1.0 else x * self.cfg.skip_scale

    def _branch(self, x, fn, pre, post, ls):
        pos = self.cfg.norm_position
        h = fn(pre(x) if pos in ("pre", "sandwich") else x)
        h = self._finish_branch(post(h), ls)
        out = self._skip(x) + h
        return pre(out) if pos == "post" else out

    def forward(self, x, key_padding_mask=None, positional=None, positions=None, causal=False,
                memory=None, memory_mask=None, cache=None):
        extra = {"cache": cache} if cache is not None else {}

        def mix(h):
            return self.mixer(h, key_padding_mask=key_padding_mask, positional=positional, positions=positions,
                              causal=causal, **extra)

        if self.cfg.parallel:
            pos = self.cfg.norm_position
            n = self.norm1(x) if pos in ("pre", "sandwich") else x
            out = self._skip(x) + self._finish_branch(self.norm1_post(mix(n)), self.ls1) \
                + self._finish_branch(self.norm2_post(self.ffn(n)), self.ls2)
            if self.cross is not None and memory is not None:
                out = self._branch(out, lambda h: self.cross(h, kv=memory, key_padding_mask=memory_mask),
                                   self.norm_c, self.norm_c_post, self.ls_c)
            return self.norm1(out) if pos == "post" else out

        x = self._branch(x, mix, self.norm1, self.norm1_post, self.ls1)
        if self.cross is not None and memory is not None:
            x = self._branch(x, lambda h: self.cross(h, kv=memory, key_padding_mask=memory_mask),
                             self.norm_c, self.norm_c_post, self.ls_c)
        return self._branch(x, self.ffn, self.norm2, self.norm2_post, self.ls2)


# ===========================================================================
# Generierung
# ===========================================================================

class GenerationConfig(BaseConfig):
    __title__ = "Generierung"
    __tooltip__ = T(
        "Einstellungen für das Erzeugen von Text/Token-Folgen.",
        "Steuern Kreativität vs. Verlässlichkeit der Ausgabe.",
        "Sprachmodelle (decoder_only mit tokens).",
    )
    max_new_tokens = Param(50, min=1, tooltip=T(
        "Maximale Anzahl neu erzeugter Tokens.", "Begrenzt Länge und Laufzeit.", "Je nach Anwendung."))
    temperature = Param(1.0, min=0.0, tooltip=T(
        "Sampling-Temperatur (0 = immer das wahrscheinlichste Token).",
        "Höher = kreativer/zufälliger, niedriger = fokussierter.",
        "Fakten: 0–0.3; kreatives Schreiben: 0.7–1.2.",
    ))
    top_k = Param(None, type=int, min=1, tooltip=T(
        "Nur aus den k wahrscheinlichsten Tokens ziehen.", "Schneidet unwahrscheinlichen Unsinn ab.", "Typisch 40–100."))
    top_p = Param(None, type=float, min=0.0, max=1.0, tooltip=T(
        "Nucleus-Sampling: kleinste Menge mit kumulierter Wahrscheinlichkeit ≥ p.",
        "Passt die Auswahlgröße dynamisch an die Unsicherheit an.", "Typisch 0.9–0.95."))
    min_p = Param(None, type=float, min=0.0, max=1.0, tooltip=T(
        "Nur Tokens mit p ≥ min_p · p_max zulassen.", "Robust bei hohen Temperaturen.", "0.05–0.1."),
        level=Level.ADVANCED)
    repetition_penalty = Param(1.0, min=0.0, tooltip=T(
        "Strafe für bereits vorgekommene Tokens (> 1 = weniger Wiederholungen).",
        "Verhindert Endlosschleifen.", "1.1–1.3 bei Wiederholungsproblemen."), level=Level.ADVANCED)
    typical_p = Param(None, type=float, min=0.0, max=1.0, tooltip=T(
        "Locally Typical Sampling: nur Tokens, deren Informationsgehalt nahe der erwarteten Entropie liegt (kumulierte "
        "Masse p).", "Vermeidet sowohl banale als auch absurde Fortsetzungen – oft natürlicherer Text als top_p.",
        "0.9–0.95."), level=Level.ADVANCED)
    presence_penalty = Param(0.0, tooltip=T(
        "Zieht einmalig einen Betrag von den Logits jedes schon vorgekommenen Tokens ab (OpenAI-Semantik).",
        "Ermutigt neue Themen, ohne häufige Wörter pauschal zu bestrafen.", "0–1."), level=Level.ADVANCED)
    frequency_penalty = Param(0.0, tooltip=T(
        "Zieht Betrag × Häufigkeit von den Logits bereits vorgekommener Tokens ab (OpenAI-Semantik).",
        "Je öfter ein Wort schon vorkam, desto unwahrscheinlicher.", "0–1."), level=Level.ADVANCED)
    logit_bias = Param({}, tooltip=T(
        "Feste Aufschläge auf Logits einzelner Tokens {Token-ID: Bias}; −100 sperrt ein Token praktisch, +100 erzwingt es.",
        "Gezieltes Steuern einzelner Wörter/Formate.", "{\"13\": -100}."), level=Level.ADVANCED)
    min_new_tokens = Param(0, min=0, tooltip=T(
        "Mindestanzahl neuer Tokens, bevor das Ende-Token (eos) erlaubt ist.", "Verhindert zu kurze Antworten.", "0–20."),
        level=Level.ADVANCED)
    stop_token_ids = Param([], item_type=int, tooltip=T(
        "Weitere Token-IDs, die die Generierung beenden (zusätzlich zu eos_token_id).", "Mehrere Ende-Marken.",
        "z. B. Zeilenumbruch bei Einzeilern."), level=Level.ADVANCED)
    seed = Param(None, type=int, tooltip=T(
        "Zufalls-Seed nur für das Sampling dieser Generierung (None = globaler Zufall).",
        "Gleicher Prompt + gleicher Seed = gleicher Text; ändert den Zufall des restlichen Programms nicht.",
        "Reproduzierbare Ausgaben, Tests."), level=Level.ADVANCED)
    eos_token_id = Param(None, type=int, tooltip=T(
        "Token, das die Generierung beendet.", "Stoppt, sobald alle Sequenzen es erzeugt haben.", "Wenn vorhanden."))
    num_beams = Param(1, min=1, tooltip=T(
        "Beam Search: so viele Kandidaten-Fortsetzungen parallel verfolgen (1 = aus).",
        "Findet wahrscheinlichere Gesamtfolgen als Token-für-Token-Auswahl – besser für Übersetzung, "
        "Zusammenfassung, Antworten mit fester Lösung.", "3–8; für kreative Texte lieber Sampling.",
        "Mit Cache (Prompt nur einmal, ein Token je Strahl und Schritt); Temperatur, Strafen, logit_bias und die "
        "Filter top_k/top_p wirken auf die Strahlen."), on=4)
    length_penalty = Param(1.0, tooltip=T(
        "Beam Search: Bewertung = log-Wahrscheinlichkeit / Länge^length_penalty.",
        "> 1 bevorzugt längere, < 1 kürzere Ausgaben.", "1.0."), level=Level.ADVANCED)
    no_repeat_ngram_size = Param(0, min=0, tooltip=T(
        "Kein n-Gramm dieser Länge darf sich wiederholen (0 = aus).", "Verhindert Wiederholungsschleifen zuverlässig.",
        "3 bei Wiederholungen."), level=Level.ADVANCED, on=3)
    use_cache = Param(True, tooltip=T(
        "KV-/Zustands-Cache verwenden (nur neue Tokens berechnen).",
        "Pro Token nur ein Schritt statt kompletter Neuberechnung – oft 5–50× schneller.",
        "Immer an; aus nur zum Vergleichen. Mixer ohne Cache-Unterstützung schalten ihn automatisch ab.",
    ), group="Cache")
    cache = NestedParam(KVCacheConfig, group="Cache", level=Level.ADVANCED)
    prefill_chunk = Param(None, type=int, min=1, group="Cache", level=Level.ADVANCED, tooltip=T(
        "Langen Prompt in Stücken dieser Länge vorverarbeiten (Chunked Prefill, None = am Stück).",
        "Spitzenbedarf der Attention sinkt von Länge² auf Stück × Länge – lange Kontexte passen auch auf kleine "
        "Geräte. Das Ergebnis ist identisch.",
        "Lange Prompts, wenig Speicher.", "256–2048; nur mit Cache und ohne attention_mask."))


def _ban_repeats(logits: torch.Tensor, ids: torch.Tensor, n: int) -> torch.Tensor:
    """Verbietet Tokens, die ein schon vorhandenes n-Gramm wiederholen würden."""
    if n <= 0 or ids.shape[1] < n:
        return logits
    logits = logits.clone()
    for row, seq in enumerate(ids.tolist()):
        prefix = tuple(seq[len(seq) - n + 1:]) if n > 1 else ()
        banned = {seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i:i + n - 1]) == prefix}
        if banned:
            logits[row, list(banned)] = float("-inf")
    return logits


def _typical_filter(logits: torch.Tensor, mass: float) -> torch.Tensor:
    """Locally Typical Sampling (Meister et al. 2022): Tokens nach |−log p − H| ordnen, bis ``mass`` erreicht ist."""
    logp = logits.log_softmax(-1)
    probs = logp.exp()
    entropy = -(probs * logp.clamp_min(-1e4)).sum(-1, keepdim=True)
    shifted = (-logp - entropy).abs()
    sorted_shift, idx = torch.sort(shifted, dim=-1)
    cum = probs.gather(-1, idx).cumsum(-1)
    remove = cum - probs.gather(-1, idx) >= mass                    # das Token, das die Masse überschreitet, bleibt
    remove[..., 0] = False
    drop = torch.zeros_like(remove).scatter(-1, idx, remove)
    return logits.masked_fill(drop, float("-inf"))


def adjust_logits(logits: torch.Tensor, ids: torch.Tensor, g: GenerationConfig, n_new: int,
                  eos_ids: tuple[int, ...] = ()) -> torch.Tensor:
    """Wendet alle Steuerungen **vor** der Auswahl an: Wiederholungs-/Präsenz-/Häufigkeitsstrafe, ``logit_bias``,
    n-Gramm-Sperre und ``min_new_tokens`` (Ende-Tokens gesperrt, bis genug Tokens erzeugt wurden). ``ids`` = bisherige
    Folge ``[B, T]`` (Prompt + Erzeugtes)."""
    if g.repetition_penalty != 1.0:
        prev = torch.gather(logits, 1, ids)
        prev = torch.where(prev > 0, prev / g.repetition_penalty, prev * g.repetition_penalty)
        logits = logits.scatter(1, ids, prev)
    if g.presence_penalty or g.frequency_penalty:
        counts = torch.zeros_like(logits).scatter_add_(1, ids, torch.ones_like(ids, dtype=logits.dtype))
        logits = logits - g.frequency_penalty * counts - g.presence_penalty * (counts > 0).to(logits.dtype)
    if g.logit_bias:
        logits = logits.clone()
        for token, bias in g.logit_bias.items():
            t = int(token)
            if 0 <= t < logits.shape[-1]:
                logits[:, t] += float(bias)
    logits = _ban_repeats(logits, ids, g.no_repeat_ngram_size)
    if g.min_new_tokens and n_new < g.min_new_tokens and eos_ids:
        logits = logits.clone()
        logits[:, list(eos_ids)] = float("-inf")
    return logits


def pick_token(logits: torch.Tensor, g: GenerationConfig, generator: torch.Generator | None = None) -> torch.Tensor:
    """Wählt aus (bereits angepassten) Logits das nächste Token ``[B, 1]``: argmax bei Temperatur 0, sonst Sampling mit
    top_k / min_p / top_p / typical_p."""
    if g.temperature == 0:
        return logits.argmax(-1, keepdim=True)
    filtered = _filter_logits(logits / g.temperature, g)
    if g.typical_p is not None:
        filtered = _typical_filter(filtered, g.typical_p)
    return torch.multinomial(filtered.softmax(-1), 1, generator=generator)


def _filter_logits(logits: torch.Tensor, g: GenerationConfig) -> torch.Tensor:
    if g.top_k is not None:
        kth = torch.topk(logits, min(g.top_k, logits.shape[-1]), dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if g.min_p is not None:
        probs = logits.softmax(-1)
        logits = logits.masked_fill(probs < g.min_p * probs.amax(-1, keepdim=True), float("-inf"))
    if g.top_p is not None:
        sorted_logits, idx = torch.sort(logits, descending=True, dim=-1)
        cum = sorted_logits.softmax(-1).cumsum(-1)
        remove = cum - sorted_logits.softmax(-1) > g.top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    return logits


# ===========================================================================
# Transformer-Modell
# ===========================================================================

class TransformerConfig(ModelConfig):
    __title__ = "Transformer"
    __tooltip__ = T(
        "Transformer-Modell (Decoder, Encoder oder Encoder-Decoder).",
        "Die vielseitigste Architektur der modernen KI – Sprache, Bilder, Zeitreihen, Audio, Multimodal.",
        "Sprachmodelle, Klassifikation, Übersetzung, Vision Transformer, Prognosen.",
    )

    init = NestedParam(InitConfig, level=Level.ADVANCED, group="Initialisierung", default_factory=lambda: InitConfig(
        embedding={"name": "normal", "std": 0.02}, linear_bias="zeros"), tooltip=T(
        "Initialisierung (Transformer-Standard: Embeddings ~ N(0, 0.02²), Biases 0).",
        "Kleine Embeddings halten die Logits gebundener Ausgabegewichte anfangs klein → stabiler Start.",
        "GPT-2-Schema zusätzlich: linear_weight normal(0.02) + residual_projection scaled_normal.",
    ))

    # --- Grundarchitektur --------------------------------------------------
    architecture = Param("decoder_only", choices={
        "decoder_only": "kausal, generativ (GPT, LLaMA)",
        "encoder_only": "bidirektional, verstehend (BERT, ViT)",
        "encoder_decoder": "Eingabe lesen, Ausgabe erzeugen (T5, Übersetzung)",
    }, tooltip=T("Grundarchitektur.", "Bestimmt Maskierung, Datenfluss und Einsatzzweck.", "Siehe Optionen."),
        group="Architektur")
    input_type = Param("tokens", choices={
        "tokens": "Ganzzahl-IDs (Text) → Embedding",
        "continuous": "Vektoren pro Schritt → lineare Projektion",
        "patches": "Bilder → Patch-Embedding (ViT)",
    }, tooltip=T("Art der Eingabedaten.", "Bestimmt die Eingangsschicht.", "Text: tokens; Zeitreihen: continuous."),
        group="Architektur")
    vocab_size = Param(1000, min=1, tooltip=T(
        "Vokabulargröße (nur tokens).", "Anzahl unterscheidbarer Tokens.", "Zeichen-Modelle: ~100; BPE: 32k–256k."),
        group="Architektur")
    input_dim = Param(8, min=1, tooltip=T(
        "Features pro Zeitschritt (nur continuous).", "Breite der Eingabevektoren.", "Anzahl Sensoren/Variablen."),
        group="Architektur")
    image_channels = Param(3, min=1, tooltip=T("Bildkanäle (nur patches).", "RGB = 3.", "ViT."), group="Architektur")
    image_size = Param([32, 32], item_type=int, min=1, length=2, tooltip=T(
        "Bildgröße [H, W] (nur patches).", "Bestimmt Anzahl der Patches.", "ViT."), group="Architektur")
    patch_size = Param(4, min=1, tooltip=T(
        "Kantenlänge eines Patches (nur patches).",
        "Kleinere Patches = mehr Tokens = feiner, aber quadratisch teurer.",
        "ViT-B/16: 16; kleine Bilder: 4.",
    ), group="Architektur")
    output_dim = Param(None, type=int, min=1, tooltip=T(
        "Ausgabegröße. None = vocab_size (Sprachmodell) bzw. Pflicht bei anderen Aufgaben.",
        "Klassen bei Klassifikation, Zielgrößen bei Regression.",
        "Klassifikation mit pooling ≠ none: Klassenzahl.",
    ), group="Architektur")
    d_model = Param(128, min=1, tooltip=T(
        "Modellbreite (Größe der Repräsentation jedes Tokens).",
        "Hauptregler der Kapazität (Parameter wachsen ~quadratisch).",
        "Klein 128–512, mittel 768–2048, groß 4096+.",
    ), group="Größe")
    n_layers = Param(4, min=1, tooltip=T(
        "Anzahl Blöcke (beim encoder_decoder: Decoder-Blöcke).",
        "Mehr Tiefe = abstraktere Verarbeitung.",
        "Klein 2–6, mittel 12–24, groß 32–80+.",
    ), group="Größe")
    n_encoder_layers = Param(None, type=int, min=1, tooltip=T(
        "Encoder-Blöcke (nur encoder_decoder; None = n_layers).", "Getrennte Tiefe für Lesen/Schreiben.", "T5: gleich."),
        group="Größe")
    max_seq_len = Param(256, min=1, tooltip=T(
        "Maximale Sequenzlänge.", "Größe von Positionstabellen; längere Eingaben nicht möglich (außer RoPE/ALiBi).",
        "Kontextlänge der Anwendung.",
    ), group="Größe")

    # --- Blöcke ------------------------------------------------------------
    block = NestedParam(TransformerBlockConfig, group="Blöcke")
    encoder_block = NestedParam(TransformerBlockConfig, default_none=True, level=Level.ADVANCED, group="Blöcke",
                                tooltip=T("Abweichender Block-Bauplan für den Encoder (None = wie block).",
                                          "Encoder und Decoder können völlig verschieden sein.", "encoder_decoder."))
    layer_overrides = Param({}, level=Level.ADVANCED, group="Blöcke", tooltip=T(
        "Schichtweise Abweichungen des (Decoder-)Stapels: {selektor: {einstellung: wert}}.",
        "Jede einzelne Schicht kann anders gebaut sein.",
        "Hybride, lokale/globale Attention im Wechsel, MoE nur in manchen Schichten.",
        "Beispiel: {'1::2': {'ffn': 'moe'}, '-1': {'mixer.num_heads': 16}}",
    ))
    encoder_layer_overrides = Param({}, level=Level.ADVANCED, group="Blöcke", tooltip=T(
        "Schichtweise Abweichungen des Encoders.", "Wie layer_overrides.", "encoder_decoder."))
    drop_path_schedule = Param("linear", choices={"constant": "überall gleich", "linear": "von 0 linear ansteigend"},
                               level=Level.EXPERT, group="Blöcke", tooltip=T(
        "Verteilung von drop_path über die Tiefe.", "Frühe Schichten seltener auslassen.", "Bei drop_path > 0."))

    # --- Positionen & Embeddings ------------------------------------------
    positional = ComponentParam("positional", "rope", group="Positionen", tooltip=T(
        "Positionskodierung.", "Gibt dem Modell Reihenfolge-Information.", "rope (Text), learned (ViT), sinusoidal."))
    embedding_dropout = Param(0.0, min=0.0, max=1.0, group="Regularisierung", tooltip=T(
        "Dropout nach dem Embedding.", "Regularisiert Eingaberepräsentationen.", "Kleine Datensätze."))
    embedding_scale = Param(None, type=bool, level=Level.EXPERT, group="Positionen", tooltip=T(
        "Embeddings mit √d_model multiplizieren (None = automatisch: an bei 'sinusoidal').",
        "Balanciert Token- gegen Positionssignal: ohne Skalierung gehen kleine Token-Embeddings im festen "
        "Sinus-Signal (Amplitude 1) unter (Original-Transformer skaliert deshalb).",
        "Sinusoidale Positionen, Gemma.",
    ))
    embedding_norm = ComponentParam("normalization", None, level=Level.EXPERT, group="Positionen", tooltip=T(
        "Normalisierung direkt nach dem Embedding.", "Stabilisiert sehr große Vokabulare (BLOOM).", "Selten."))
    tie_embeddings = Param(True, level=Level.ADVANCED, group="Ausgabe", tooltip=T(
        "Ausgabe-Gewichte = Embedding-Gewichte (Weight Tying).",
        "Spart vocab·d Parameter und verbessert oft kleine Sprachmodelle.",
        "Sprachmodelle (nur wenn output_dim = vocab_size und kein Kopf-MLP).",
    ))
    pad_token_id = Param(None, type=int, level=Level.ADVANCED, group="Architektur", tooltip=T(
        "Padding-Token: daraus wird automatisch die Padding-Maske erzeugt.",
        "Padding wird von Attention ignoriert.", "Batches mit unterschiedlich langen Texten."))
    num_register_tokens = Param(0, min=0, level=Level.EXPERIMENTAL, group="Architektur", tooltip=T(
        "Zusätzliche lernbare 'Register'-Tokens am Sequenzanfang.",
        "Geben dem Modell Notizplatz; reduziert Artefakte in Attention-Karten (ViT-Register).",
        "Vision Transformer, Forschung.",
    ))

    # --- Ausgabe -----------------------------------------------------------
    final_norm = Param(True, level=Level.ADVANCED, group="Ausgabe", tooltip=T(
        "Normalisierung nach dem letzten Block.", "Bei Pre-Norm nötig, damit die Ausgabe skaliert ist.", "Pre-Norm: an."))
    pooling = Param("none", choices={
        "none": "eine Ausgabe pro Position [B, T, out] (Sprachmodell, Tagging)",
        "cls": "lernbares CLS-Token am Anfang (BERT/ViT-Klassifikation)",
        "mean": "Mittelwert über gültige Positionen",
        "max": "Maximum über Positionen",
        "last": "letzte gültige Position (für kausale Modelle)",
    }, group="Ausgabe", tooltip=T("Verdichtung zu einem Vektor pro Sequenz.", "Für sequenzweise Vorhersagen.",
                                  "Klassifikation: cls/mean; Decoder: last."))
    head_hidden_dims = Param([], item_type=int, min=1, level=Level.ADVANCED, group="Ausgabe", tooltip=T(
        "Versteckte Schichten des Ausgabekopfs.", "Mehr Kapazität im Kopf.", "Meist leer."))
    head_activation = ComponentParam("activation", "gelu", level=Level.ADVANCED, group="Ausgabe", tooltip=T(
        "Aktivierung im Kopf-MLP.", "Nichtlinearität.", "Nur mit head_hidden_dims."))
    head_bias = Param(False, level=Level.EXPERT, group="Ausgabe", tooltip=T(
        "Bias der Ausgabeschicht.", "Sprachmodelle meist ohne.", "Klassifikation: an."))
    logit_softcap = Param(None, type=float, min=1e-6, level=Level.EXPERT, group="Ausgabe", tooltip=T(
        "Weiche Obergrenze der Ausgabe-Logits: cap·tanh(x/cap).",
        "Verhindert überkonfidente Vorhersagen und Instabilität.", "Gemma 2: 30."))

    def resolved_output_dim(self) -> int:
        if self.output_dim is not None:
            return self.output_dim
        if self.input_type == "tokens" and self.pooling == "none":
            return self.vocab_size
        if self.input_type == "continuous" and self.pooling == "none":
            return self.input_dim
        raise ConfigError("output_dim muss gesetzt sein (z. B. Klassenzahl): mit pooling/patches wird aus dem Transformer "
                          "ein Klassifikator bzw. Regressor – für ein Sprachmodell pooling = 'none' lassen.")

    def num_patches(self) -> int:
        h, w = self.image_size
        return (h // self.patch_size) * (w // self.patch_size)

    def check(self) -> list[str]:
        problems = validate_overrides(self.block, self.layer_overrides, self.n_layers)
        if self.architecture == "encoder_decoder":
            enc = self.encoder_block or self.block
            problems += validate_overrides(enc, self.encoder_layer_overrides, self.n_encoder_layers or self.n_layers)
        if self.input_type == "patches":
            h, w = self.image_size
            if h % self.patch_size or w % self.patch_size:
                problems.append("image_size muss durch patch_size teilbar sein.")
            if self.architecture == "encoder_decoder":
                problems.append("patches wird nur für decoder_only/encoder_only unterstützt.")
        if self.pooling == "cls" and self.architecture == "decoder_only":
            problems.append("pooling='cls' ist bei kausalen Decodern wirkungslos (CLS sieht nur sich) – nutze 'last'.")
        if self.architecture == "encoder_decoder" and self.pooling != "none":
            problems.append("encoder_decoder unterstützt nur pooling='none'.")
        return problems


class Transformer(BaseModel):
    """Transformer gemäß ``TransformerConfig``.

    Aufruf:
        * decoder_only / encoder_only: ``model(inputs, attention_mask=None)``
        * encoder_decoder: ``model(inputs, decoder_inputs=..., attention_mask=None, decoder_attention_mask=None)``

    ``attention_mask``: ``[B, T]`` mit ``True``/1 = gültig, ``False``/0 = Padding.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__(config)
        config.validate()
        c = config
        d = c.d_model
        self.out_dim = c.resolved_output_dim()
        self.n_prefix = c.num_register_tokens + (1 if c.pooling == "cls" else 0)
        seq_len = (c.num_patches() if c.input_type == "patches" else c.max_seq_len) + self.n_prefix

        # --- Eingangsschicht ---
        if c.input_type == "tokens":
            self.embed = nn.Embedding(c.vocab_size, d, padding_idx=c.pad_token_id)
        elif c.input_type == "continuous":
            self.embed = nn.Linear(c.input_dim, d)
        else:
            self.embed = nn.Conv2d(c.image_channels, d, c.patch_size, stride=c.patch_size)
        self.prefix = nn.Parameter(torch.randn(1, self.n_prefix, d) * 0.02) if self.n_prefix else None
        self.embed_norm = build_norm(c.embedding_norm, d) if c.embedding_norm is not None else nn.Identity()
        self.embed_drop = nn.Dropout(c.embedding_dropout)

        # --- Schicht-Konfigurationen auflösen (Basis + Overrides) ---
        is_ed = c.architecture == "encoder_decoder"
        dec_cfgs = self._resolve(c.block, c.layer_overrides, c.n_layers)
        enc_cfgs = self._resolve(c.encoder_block or c.block, c.encoder_layer_overrides,
                                 c.n_encoder_layers or c.n_layers) if is_ed else []

        # --- Positionen (ein Modul für alle Schichten; Positionsinfo wird geteilt) ---
        heads = max([getattr(b.mixer.args, "num_heads", 1) for b in dec_cfgs + enc_cfgs] or [1])
        self.positional = c.positional.build(d, d // max(1, heads), heads, seq_len)

        # --- Blockstapel ---
        self.blocks = nn.ModuleList([TransformerBlock(d, b, cross=is_ed) for b in dec_cfgs])
        if is_ed:
            self.encoder_blocks = nn.ModuleList([TransformerBlock(d, b) for b in enc_cfgs])
            self.encoder_norm = build_norm(c.block.norm, d) if c.final_norm else nn.Identity()
            if c.input_type == "tokens":
                self.decoder_embed = self.embed  # gemeinsames Vokabular
            else:
                self.decoder_embed = nn.Linear(self.out_dim, d)
        self.final_norm = build_norm(c.block.norm, d) if c.final_norm else nn.Identity()

        # --- Kopf ---
        head: list[nn.Module] = []
        dims = [d] + list(c.head_hidden_dims)
        for i in range(len(c.head_hidden_dims)):
            head += [nn.Linear(dims[i], dims[i + 1]), c.head_activation.build()]
        self.head_mlp = nn.Sequential(*head)
        self.lm_head = nn.Linear(dims[-1], self.out_dim, bias=c.head_bias)
        if (c.tie_embeddings and c.input_type == "tokens" and self.out_dim == c.vocab_size
                and not c.head_hidden_dims):
            self.lm_head.weight = self.embed.weight
        self.finish()

    # ------------------------------------------------------------ Aufbau-Hilfen
    def _resolve(self, base: TransformerBlockConfig, overrides: dict, n: int) -> list[TransformerBlockConfig]:
        """Konfiguration jeder einzelnen Schicht: Basis + passende Overrides (+ Drop-Path-Verlauf)."""
        cfgs = []
        for i in range(n):
            cfg = resolve_layer_config(base, overrides, i, n)
            if self.config.drop_path_schedule == "linear" and n > 1:
                cfg.drop_path = cfg.drop_path * i / (n - 1)
            cfgs.append(cfg)
        return cfgs

    def depth(self) -> int:
        return len(self.blocks) + len(getattr(self, "encoder_blocks", []))

    def checkpointable_blocks(self) -> list[nn.Module]:
        return list(getattr(self, "encoder_blocks", [])) + list(self.blocks)

    # ------------------------------------------------------------ Vorwärts
    def _embed(self, x: torch.Tensor, embed: nn.Module, mask: torch.Tensor | None, with_prefix: bool = True,
               offset: int = 0):
        c = self.config
        h = embed(x)
        if c.input_type == "patches" and h.dim() == 4:
            # Patch-Embedding (Conv2d) [B, D, H', W'] → [B, N, D]. Bewusst an der Form erkannt, nicht per
            # ``embed is self.embed``: beim Export älterer PyTorch-Versionen ist das Modul dort ein anderes Objekt.
            h = h.flatten(2).transpose(1, 2)
        scale = c.embedding_scale if c.embedding_scale is not None else c.positional.name == "sinusoidal"
        if scale:
            h = h * (c.d_model ** 0.5)
        if self.prefix is not None and with_prefix and offset == 0:
            h = torch.cat([self.prefix.expand(h.shape[0], -1, -1).to(h.dtype), h], dim=1)
            if mask is not None:
                mask = torch.cat([torch.ones(mask.shape[0], self.n_prefix, dtype=mask.dtype, device=mask.device), mask], 1)
        self.positional.check_length(offset + h.shape[1])
        positions = torch.arange(offset, offset + h.shape[1], device=h.device)
        h = self.positional.embed(h, positions)
        return self.embed_drop(self.embed_norm(h)), mask, positions

    def _auto_mask(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor | None:
        if mask is not None:
            return mask.bool()
        if self.config.pad_token_id is not None and self.config.input_type == "tokens":
            return x != self.config.pad_token_id
        return None

    def encode(self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None,
               cache: ModelCache | None = None) -> tuple[torch.Tensor, Any]:
        """Läuft durch Embedding + (Encoder-)Blöcke; liefert Repräsentation und Maske.

        Mit ``cache`` (nur decoder_only) enthält ``inputs`` nur die **neuen** Tokens;
        frühere Positionen kommen aus dem Cache (siehe ``new_cache``).
        """
        if not masks_shared():                       # Export/Tracing: ohne Kontextmanager (siehe attention.masks_shared)
            return self._encode(inputs, attention_mask, cache)
        with shared_masks():                         # die Attention-Maske wird je Vorwärtslauf nur einmal gebaut
            return self._encode(inputs, attention_mask, cache)

    def _encode(self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None,
                cache: ModelCache | None = None) -> tuple[torch.Tensor, Any]:
        c = self.config
        mask = self._auto_mask(inputs, attention_mask)
        if cache is not None and c.architecture != "decoder_only":
            raise ValueError("Ein Cache ist nur bei architecture='decoder_only' möglich.")
        offset = cache.seen if cache is not None else 0
        h, mask, positions = self._embed(inputs, self.embed, mask, offset=offset)
        if c.architecture == "encoder_decoder":
            for block in self.encoder_blocks:
                h = block(h, key_padding_mask=mask, positional=self.positional, positions=positions, causal=False)
            return self.encoder_norm(h), mask
        causal = c.architecture == "decoder_only"
        for i, block in enumerate(self.blocks):
            h = block(h, key_padding_mask=mask, positional=self.positional, positions=positions, causal=causal,
                      **({"cache": cache[i]} if cache is not None else {}))
        if cache is not None:
            cache.seen += h.shape[1]
        return self.final_norm(h), mask

    # ------------------------------------------------------------ Cache
    def supports_cache(self) -> bool:
        """``True``, wenn alle Mixer des (Decoder-)Stapels einen Generierungs-Cache unterstützen."""
        return self.config.architecture == "decoder_only" and all(module_supports_cache(b.mixer) for b in self.blocks)

    def supports_rollback(self) -> bool:
        """Lässt sich der Cache auf frühere Positionen zurückrollen (Voraussetzung für spekulatives Dekodieren und
        teilweise Wiederverwendung im Präfix-Cache)? Nur bei reinen Attention-Caches."""
        return self.supports_cache() and all(getattr(b.mixer, "croppable_cache", False) for b in self.blocks)

    def new_cache(self, cfg: KVCacheConfig | dict | None = None) -> ModelCache:
        """Leerer Cache für ``forward(..., cache=...)`` bzw. eigene Generierungsschleifen."""
        if not self.supports_cache():
            raise ValueError("Mindestens ein Mixer dieses Modells unterstützt keinen Cache (oder kein decoder_only).")
        return ModelCache(len(self.blocks), cfg)

    def forward(self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None,
                decoder_inputs: torch.Tensor | None = None,
                decoder_attention_mask: torch.Tensor | None = None,
                cache: ModelCache | None = None) -> torch.Tensor:
        if not masks_shared():                       # Export/Tracing: ohne Kontextmanager (siehe attention.masks_shared)
            return self._forward(inputs, attention_mask, decoder_inputs, decoder_attention_mask, cache)
        with shared_masks():                         # Encoder, Decoder und Kreuz-Attention teilen gleiche Masken
            return self._forward(inputs, attention_mask, decoder_inputs, decoder_attention_mask, cache)

    def _forward(self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None,
                 decoder_inputs: torch.Tensor | None = None, decoder_attention_mask: torch.Tensor | None = None,
                 cache: ModelCache | None = None) -> torch.Tensor:
        c = self.config
        if c.architecture == "encoder_decoder":
            if decoder_inputs is None:
                raise ConfigError("Encoder-Decoder-Transformer braucht decoder_inputs – das Paradigma 'seq2seq' liefert sie "
                                  "(oder architecture = 'decoder_only'/'encoder_only' wählen).")
            memory, mem_mask = self.encode(inputs, attention_mask)
            dmask = self._auto_mask(decoder_inputs, decoder_attention_mask)
            h, dmask, positions = self._embed(decoder_inputs, self.decoder_embed, dmask, with_prefix=False)
            for block in self.blocks:
                h = block(h, key_padding_mask=dmask, positional=self.positional, positions=positions, causal=True,
                          memory=memory, memory_mask=mem_mask)
            h = self.final_norm(h)
            return self._head(h)

        has_prefix = cache is None or cache.seen == 0  # mit Cache stehen Präfix-Tokens nur im ersten Aufruf
        h, mask = self.encode(inputs, attention_mask, cache=cache)
        return self._head(self._pool(h, mask, has_prefix))

    def _pool(self, h: torch.Tensor, mask: torch.Tensor | None, has_prefix: bool = True) -> torch.Tensor:
        p = self.config.pooling
        if p == "none":
            return h[:, self.n_prefix:] if self.n_prefix and has_prefix else h
        if p == "cls":
            return h[:, self.n_prefix - 1]
        body = h[:, self.n_prefix:]
        m = mask[:, self.n_prefix:] if mask is not None else None
        if p == "mean":
            if m is None:
                return body.mean(1)
            w = m.to(body.dtype).unsqueeze(-1)
            return (body * w).sum(1) / w.sum(1).clamp_min(1.0)
        if p == "max":
            if m is not None:
                body = body.masked_fill(~m.unsqueeze(-1), torch.finfo(body.dtype).min)
            return body.amax(1)
        # last: letzte gültige Position
        if m is None:
            return body[:, -1]
        idx = (m.long().cumsum(1).argmax(1)).clamp_min(0)
        return body[torch.arange(body.shape[0], device=body.device), idx]

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(self.head_mlp(h))
        cap = self.config.logit_softcap
        return cap * torch.tanh(logits / cap) if cap is not None else logits

    # ------------------------------------------------------------ Generierung
    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, generation: GenerationConfig | None = None,
                 attention_mask: torch.Tensor | None = None, **overrides: Any) -> torch.Tensor:
        """Autoregressive Generierung (decoder_only + tokens).

        Mit ``use_cache`` (Standard) wird der Prompt einmal komplett verarbeitet
        ("Prefill"), danach pro Schritt nur das neue Token. Ohne Cache wird
        jedes Mal die ganze (auf ``max_seq_len`` gekürzte) Sequenz neu berechnet.
        """
        g = (generation or GenerationConfig()).replace(**overrides)
        if g.num_beams > 1:
            return self._beam_search(input_ids, g, attention_mask)
        ids = input_ids
        for nxt in self.generate_stream(input_ids, g, attention_mask):
            ids = torch.cat([ids, nxt], dim=1)
        return ids

    @torch.no_grad()
    def generate_stream(self, input_ids: torch.Tensor, generation: GenerationConfig | None = None,
                        attention_mask: torch.Tensor | None = None, prefilled: tuple[ModelCache, torch.Tensor] | None = None,
                        **overrides: Any):
        """Wie :meth:`generate`, liefert aber **Token für Token** (Generator): jedes Element ist das nächste Token je
        Sequenz ``[B, 1]`` – für Streaming-Ausgabe, Abbruch und Dienste. Beendete Sequenzen werden mit ``eos`` aufgefüllt.

        ``prefilled=(cache, logits)``: Der Prompt ist schon verarbeitet (z. B. aus dem Präfix-Cache): ``cache`` enthält
        alle Prompt-Tokens, ``logits`` ``[B, V]`` gehören zur letzten Prompt-Position."""
        c = self.config
        if c.architecture != "decoder_only" or c.input_type != "tokens" or c.pooling != "none":
            raise ValueError("generate() erfordert decoder_only, input_type='tokens' und pooling='none'.")
        g = (generation or GenerationConfig()).replace(**overrides)
        if g.num_beams > 1:
            raise ValueError("generate_stream unterstützt keine Beam Search – generate() verwenden.")
        was_training = self.training
        self.eval()
        ids = input_ids
        stops = tuple(dict.fromkeys(([g.eos_token_id] if g.eos_token_id is not None else []) + list(g.stop_token_ids)))
        finished = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        use_cache = g.use_cache and self.supports_cache()
        cache: ModelCache | None = None
        limit = c.max_seq_len
        mask = attention_mask
        generator = None
        if g.seed is not None:
            generator = torch.Generator(device=ids.device).manual_seed(int(g.seed))

        def prefill(tokens: torch.Tensor, m: torch.Tensor | None) -> torch.Tensor:
            nonlocal cache
            cache = self.new_cache(g.cache)
            step = g.prefill_chunk
            if step and m is None and tokens.shape[1] > step:
                for i in range(0, tokens.shape[1], step):          # Chunked Prefill: Cache stückweise füllen
                    out = self(tokens[:, i:i + step], cache=cache)
                return out[:, -1, :].float()
            return self(tokens, attention_mask=m, cache=cache)[:, -1, :].float()

        try:
            if use_cache and prefilled is not None:
                cache, logits = prefilled[0], prefilled[1].float()
            elif use_cache:
                logits = prefill(ids[:, -limit:], mask[:, -limit:] if mask is not None else None)
            for step in range(g.max_new_tokens):
                if not use_cache:
                    m = mask[:, -limit:] if mask is not None else None
                    logits = self(ids[:, -limit:], attention_mask=m)[:, -1, :].float()
                logits = adjust_logits(logits, ids, g, step, stops)
                nxt = pick_token(logits, g, generator)
                if stops:
                    pad = stops[0]
                    nxt = torch.where(finished.unsqueeze(1), torch.full_like(nxt, pad), nxt)
                    finished |= torch.isin(nxt.squeeze(1), torch.tensor(stops, device=nxt.device))
                ids = torch.cat([ids, nxt], dim=1)
                if mask is not None:
                    mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
                yield nxt
                if stops and bool(finished.all()):
                    break
                if use_cache and step + 1 < g.max_new_tokens:
                    if cache.seen + 1 > limit + self.n_prefix:
                        # Kontext voll: Cache aus den letzten Tokens neu aufbauen (overflow_keep).
                        keep = max(1, int(round(limit * g.cache.overflow_keep)))
                        logits = prefill(ids[:, -keep:], mask[:, -keep:] if mask is not None else None)
                    else:
                        logits = self(nxt, cache=cache)[:, -1, :].float()
        finally:
            self.train(was_training)

    @torch.no_grad()
    def _beam_search(self, input_ids: torch.Tensor, g: GenerationConfig,
                     attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Beam Search: je Eingabe ``num_beams`` Fortsetzungen, am Ende die beste (längennormiert).

        Mit Cache (Standard, wenn der Cache zurückgeordnet werden kann): Der Prompt wird **einmal** verarbeitet, die
        Strahlen teilen sich den Anfang; pro Schritt nur ein neues Token je Strahl. Temperatur, Wiederholungs-/Präsenz-/
        Häufigkeitsstrafen, ``logit_bias``, ``min_new_tokens`` und die Filter top_k/top_p/min_p wirken auf die Strahlen
        wie beim Sampling."""
        was_training = self.training
        self.eval()
        b, k, limit = input_ids.shape[0], g.num_beams, self.config.max_seq_len
        start = input_ids.shape[1]
        seqs = input_ids.repeat_interleave(k, 0)
        mask = attention_mask.repeat_interleave(k, 0) if attention_mask is not None else None
        scores = torch.full((b, k), float("-inf"), device=seqs.device)
        scores[:, 0] = 0.0
        done = torch.zeros(b * k, dtype=torch.bool, device=seqs.device)
        eos = g.eos_token_id
        stops = tuple(dict.fromkeys(([eos] if eos is not None else []) + list(g.stop_token_ids)))
        use_cache = g.use_cache and self.supports_cache() and mask is None
        cache = None
        logits = None
        if use_cache:
            cache = self.new_cache(g.cache)
            logits = self(input_ids[:, -limit:], cache=cache)[:, -1, :].float()           # Prompt nur einmal
            cache.reorder(torch.arange(b, device=seqs.device).repeat_interleave(k), b)      # …und auf alle Strahlen verteilen
            logits = logits.repeat_interleave(k, 0)
        for step in range(g.max_new_tokens):
            if logits is None:
                m = mask[:, -limit:] if mask is not None else None
                logits = self(seqs[:, -limit:], attention_mask=m)[:, -1, :].float()
            logits = adjust_logits(logits, seqs, g, step, stops)
            if g.temperature not in (0, 1.0):
                logits = logits / g.temperature
            logp = _filter_logits(logits, g).log_softmax(-1)
            if stops and done.any():           # fertige Strahlen: nur noch das Ende-Token, Bewertung bleibt
                logp[done] = float("-inf")
                logp[done, stops[0]] = 0.0
            vocab = logp.shape[-1]
            total = (scores.reshape(-1, 1) + logp).reshape(b, k * vocab)
            best, flat = total.topk(k, -1)
            beam, token = flat // vocab, flat % vocab
            rows = (torch.arange(b, device=seqs.device)[:, None] * k + beam).reshape(-1)
            seqs = torch.cat([seqs[rows], token.reshape(-1, 1)], 1)
            if mask is not None:
                mask = torch.cat([mask[rows], torch.ones_like(mask[:, :1])], 1)
            scores = best
            if stops:
                done = done[rows] | torch.isin(token.reshape(-1), torch.tensor(stops, device=token.device))
                if bool(done.all()):
                    break
            if step + 1 == g.max_new_tokens:
                break
            if use_cache and cache.seen + 1 <= limit + self.n_prefix:
                cache.reorder(rows, b * k)
                logits = self(token.reshape(-1, 1), cache=cache)[:, -1, :].float()
            else:
                use_cache, logits = False, None           # Kontext voll → ab hier ohne Cache weiterrechnen
        lengths = torch.full((b * k,), seqs.shape[1] - start, device=seqs.device, dtype=torch.float)
        if stops:
            gen = seqs[:, start:]
            hit = torch.isin(gen, torch.tensor(stops, device=gen.device))
            first = torch.where(hit.any(1), hit.float().argmax(1) + 1, torch.full_like(lengths, gen.shape[1]).long())
            lengths = first.float()
        norm = scores.reshape(-1) / lengths.clamp_min(1) ** g.length_penalty
        pick = norm.reshape(b, k).argmax(-1) + torch.arange(b, device=seqs.device) * k
        self.train(was_training)
        return seqs[pick]

    def example_input(self, batch_size: int = 2) -> Any:
        c = self.config
        t = min(16, c.max_seq_len)
        if c.input_type == "tokens":
            x = torch.randint(0, c.vocab_size, (batch_size, t))
        elif c.input_type == "continuous":
            x = torch.randn(batch_size, t, c.input_dim)
        else:
            x = torch.randn(batch_size, c.image_channels, *c.image_size)
        if c.architecture == "encoder_decoder":
            dec = torch.randint(0, c.vocab_size, (batch_size, t)) if c.input_type == "tokens" \
                else torch.randn(batch_size, t, self.out_dim)
            return {"inputs": x, "decoder_inputs": dec}
        return x


MODELS.register("transformer", Transformer, config=TransformerConfig, aliases=("gpt", "bert", "vit"),
                tags=("nlp", "vision", "zeitreihen"), tooltip=T(
    "Transformer (Decoder / Encoder / Encoder-Decoder) für Text, Bilder und Zeitreihen.",
    "Extrem vielseitig; jede Schicht einzeln konfigurierbar, Mixer austauschbar.",
    "Sprachmodelle, Klassifikation, Übersetzung, ViT, Prognosen.",
))


# ===========================================================================
# Mamba-artige und hybride Modelle (spezielle Standardwerte)
# ===========================================================================

class SSMModelConfig(TransformerConfig):
    __title__ = "State-Space-Modell (Mamba-artig)"
    __tooltip__ = T(
        "Stapel selektiver Zustandsraum-Blöcke (Mamba-Prinzip) statt Attention.",
        "Lineare Kosten in der Sequenzlänge, konstanter Speicher pro Generierungsschritt.",
        "Sehr lange Sequenzen: Audio, Genomik, lange Dokumente, Sensordaten.",
    )
    block = NestedParam(TransformerBlockConfig, group="Blöcke",
                        default_factory=lambda: TransformerBlockConfig(mixer="ssm", ffn="none"))
    positional = ComponentParam("positional", "none", group="Positionen", tooltip=T(
        "Positionskodierung (SSMs brauchen keine – Reihenfolge steckt im Scan).",
        "Meist 'none'.", "SSM-Modelle."))


class HybridConfig(TransformerConfig):
    __title__ = "Hybrid (Attention + SSM)"
    __tooltip__ = T(
        "Hybrider Stapel: überwiegend SSM-Blöcke, dazwischen Attention-Blöcke (Jamba-Prinzip).",
        "Verbindet die Effizienz von SSMs mit der präzisen Abrufstärke von Attention.",
        "Lange Kontexte mit hohem Qualitätsanspruch.",
    )
    block = NestedParam(TransformerBlockConfig, group="Blöcke",
                        default_factory=lambda: TransformerBlockConfig(mixer="ssm"))
    layer_overrides = Param({"1::2": {"mixer": "attention"}}, level=Level.ADVANCED, group="Blöcke", tooltip=T(
        "Schichtweise Abweichungen; Standard: jede zweite Schicht (1, 3, 5 ...) nutzt Attention.",
        "Steuert das Mischungsverhältnis der Mixer.",
        "Jamba: 1 Attention auf 7 Mamba → {'7::8': {'mixer': 'attention'}}.",
    ))


MODELS.register("ssm", Transformer, config=SSMModelConfig, aliases=("mamba",), level=Level.ADVANCED,
                tags=("nlp", "zeitreihen"), tooltip=T(
    "Mamba-artiges State-Space-Modell.", "Linear skalierende Sequenzverarbeitung.", "Lange Sequenzen."))
MODELS.register("hybrid", Transformer, config=HybridConfig, aliases=("jamba",), level=Level.ADVANCED,
                tags=("nlp",), tooltip=T(
    "Hybrid aus SSM- und Attention-Schichten.", "Effizienz + Abrufpräzision.", "Lange Kontexte."))


# ===========================================================================
# Transformer-Block als Schicht für freie Graph-Modelle
# ===========================================================================

class BlockLayerConfig(TransformerBlockConfig):
    __title__ = "Transformer-Block (als Schicht)"
    causal = Param(False, tooltip=T("Kausale Maske.", "Nur Vergangenheit sichtbar.", "Generative Graphen."))
    positional = ComponentParam("positional", "none", tooltip=T(
        "Positionskodierung innerhalb des Blocks (rope/alibi wirken hier).", "Positionsinfo.", "Graph-Transformer."))


class _BlockLayer(nn.Module):
    def __init__(self, d_model: int, a: BlockLayerConfig, max_len: int):
        super().__init__()
        cfg = TransformerBlockConfig.from_dict({k: v for k, v in a.to_dict().items() if k not in ("causal", "positional")})
        self.block = TransformerBlock(d_model, cfg)
        heads = getattr(cfg.mixer.args, "num_heads", 1)
        self.positional = a.positional.build(d_model, d_model // max(1, heads), heads, max_len)
        self.causal = a.causal

    def forward(self, x):
        return self.block(x, positional=self.positional, causal=self.causal)


LAYERS.register("transformer_block", lambda a, in_shape: _BlockLayer(in_shape[-1], a, max(4096, in_shape[0])),
                config=BlockLayerConfig, tooltip=T(
    "Vollständiger Transformer-Block auf [B, T, D].", "Baustein für eigene Transformer-Hybride.", "Graph-Modelle."))
