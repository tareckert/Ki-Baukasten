"""
ki_baukasten.inference.speculative
==================================

**Spekulatives Dekodieren** – ein billiger „Entwurf“ rät mehrere Tokens voraus, das große Modell prüft sie **in einem
einzigen Durchlauf**. Stimmen die Tokens, entstehen mehrere Tokens pro Durchlauf des großen Modells; das Ergebnis ist
*mathematisch identisch* zur normalen Generierung (bei Temperatur 0 dieselbe Folge, sonst dieselbe Verteilung).

Entwurfsquellen:

* ``draft``: ein kleineres Modell mit demselben Vokabular (z. B. ein Schüler-Modell aus der Distillation);
* ``None``: **Prompt-Lookup** – der Entwurf kommt aus Wiederholungen im bisherigen Text (n-Gramm-Suche), ganz ohne
  zweites Modell; sehr wirksam bei Zusammenfassen, Code und Antworten, die den Prompt zitieren.

Voraussetzung: Attention-Caches (rekurrente Mixer lassen sich nicht zurückrollen), Batch 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..components.cache import CacheError
from ..models.transformer import GenerationConfig, adjust_logits, _filter_logits, _typical_filter


@dataclass
class SpecStats:
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    generated: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def tokens_per_round(self) -> float:
        """Erzeugte Tokens je Durchlauf des großen Modells (1.0 = kein Gewinn)."""
        return self.generated / self.rounds if self.rounds else 0.0

    def __str__(self) -> str:
        return (f"{self.generated} Tokens in {self.rounds} Durchläufen des großen Modells "
                f"({self.tokens_per_round:.2f} je Durchlauf), Entwurf zu {100 * self.acceptance_rate:.0f} % angenommen")


def _processed(logits: torch.Tensor, ids: torch.Tensor, g: GenerationConfig, n_new: int, stops: tuple[int, ...]
               ) -> torch.Tensor:
    """Wahrscheinlichkeitsverteilung nach allen Steuerungen (bei Temperatur 0: One-Hot auf das Maximum)."""
    z = adjust_logits(logits.float().unsqueeze(0), ids, g, n_new, stops)[0]
    if g.temperature == 0:
        return torch.nn.functional.one_hot(z.argmax(), z.shape[-1]).float()
    z = _filter_logits(z.unsqueeze(0) / g.temperature, g)
    if g.typical_p is not None:
        z = _typical_filter(z, g.typical_p)
    return z[0].softmax(-1)


def lookup_draft(seq: list[int], k: int, max_ngram: int = 3) -> list[int]:
    """Prompt-Lookup: sucht den letzten n-Gramm-Schluss früher im Text und schlägt dessen Fortsetzung vor."""
    for n in range(min(max_ngram, len(seq) - 1), 0, -1):
        tail = seq[-n:]
        for start in range(len(seq) - n - 1, -1, -1):
            if seq[start:start + n] == tail:
                follow = seq[start + n:start + n + k]
                if follow:
                    return follow
    return []


@torch.no_grad()
def speculative_generate(target, input_ids: torch.Tensor, draft=None, k: int = 4, generation: GenerationConfig | None = None,
                         attention_mask: torch.Tensor | None = None, lookup_ngram: int = 3, **overrides
                         ) -> tuple[torch.Tensor, SpecStats]:
    """Erzeugt Text wie ``target.generate``, aber mit Entwurf → (Folge ``[1, T + neu]``, Statistik)."""
    stats = SpecStats()
    seq = input_ids[0].tolist()
    for new in speculative_stream(target, input_ids, draft, k, generation, lookup_ngram, stats=stats, **overrides):
        seq.extend(new)
    return torch.tensor([seq], device=input_ids.device), stats


@torch.no_grad()
def speculative_stream(target, input_ids: torch.Tensor, draft=None, k: int = 4, generation: GenerationConfig | None = None,
                       lookup_ngram: int = 3, stats: SpecStats | None = None, **overrides):
    """Wie :func:`speculative_generate`, liefert aber nach jedem Durchlauf des großen Modells die **neuen Tokens**
    (Liste von Token-IDs) – für Streaming. ``stats`` wird laufend aktualisiert."""
    g = (generation or GenerationConfig()).replace(**overrides)
    if input_ids.shape[0] != 1:
        raise ValueError("Spekulatives Dekodieren arbeitet mit Batch 1.")
    if g.num_beams > 1:
        raise ValueError("Spekulatives Dekodieren und Beam Search lassen sich nicht kombinieren.")
    if not target.supports_rollback():
        raise CacheError("Spekulatives Dekodieren braucht reine Attention-Caches: Das Zielmodell enthält Mixer ohne Cache "
                         "oder mit rekurrentem Zustand (SSM, RNN, Faltung, Retention), den man nicht zurückrollen kann.")
    if draft is not None and not draft.supports_rollback():
        raise CacheError("Das Entwurfsmodell braucht reine Attention-Caches (kein SSM/RNN/Faltung/Retention).")
    k = max(1, int(k))
    device = input_ids.device
    stops = tuple(dict.fromkeys(([g.eos_token_id] if g.eos_token_id is not None else []) + list(g.stop_token_ids)))
    gen = torch.Generator(device=device).manual_seed(int(g.seed)) if g.seed is not None else None
    limit = target.config.max_seq_len
    seq: list[int] = input_ids[0].tolist()
    prompt_len = len(seq)
    budget = min(g.max_new_tokens, max(0, limit - prompt_len))
    stats = stats if stats is not None else SpecStats()
    was = (target.training, draft.training if draft is not None else False)
    target.eval()
    if draft is not None:
        draft.eval()

    def fresh(model, upto: int):
        cache = model.new_cache(g.cache)
        if upto > 0:
            model(torch.tensor([seq[:upto]], device=device), cache=cache)
        return cache

    try:
        t_cache = fresh(target, len(seq) - 1)
        d_cache = fresh(draft, len(seq) - 1) if draft is not None else None
        done = False
        while len(seq) - prompt_len < budget and not done:
            before = len(seq)
            n_new = len(seq) - prompt_len
            room = min(k, budget - n_new - 1, limit - len(seq) - 1)
            # ------------------------------------------------ Entwurf
            drafts: list[int] = []
            q_probs: list[torch.Tensor | None] = []
            if room > 0:
                if draft is not None:
                    ids_ctx = torch.tensor([seq], device=device)
                    feed = torch.tensor([[seq[-1]]], device=device)
                    for i in range(room):
                        logits = draft(feed, cache=d_cache)[0, -1]
                        q = _processed(logits, ids_ctx, g, n_new + i, stops)
                        tok = int(q.argmax()) if g.temperature == 0 else int(torch.multinomial(q, 1, generator=gen))
                        drafts.append(tok)
                        q_probs.append(q)
                        feed = torch.tensor([[tok]], device=device)
                        ids_ctx = torch.cat([ids_ctx, feed], dim=1)
                else:
                    drafts = lookup_draft(seq, room, lookup_ngram)
                    q_probs = [None] * len(drafts)
            # ------------------------------------------------ Prüfung durch das große Modell (ein Durchlauf)
            feed_t = torch.tensor([[seq[-1]] + drafts], device=device)
            logits_t = target(feed_t, cache=t_cache)[0].float()                    # [1 + len(drafts), V]
            stats.rounds += 1
            stats.proposed += len(drafts)
            ids_ctx = torch.tensor([seq], device=device)
            accepted = 0
            new_token = None
            for i, d in enumerate(drafts):
                p = _processed(logits_t[i], ids_ctx, g, n_new + i, stops)
                q = q_probs[i]
                if g.temperature == 0:
                    ok = int(p.argmax()) == d
                    resid = None
                else:
                    qd = float(q[d]) if q is not None else 1.0
                    ok = float(torch.rand((), generator=gen, device=device)) < min(1.0, float(p[d]) / max(qd, 1e-12))
                    if not ok:
                        resid = (p - (q if q is not None else torch.nn.functional.one_hot(torch.tensor(d, device=device),
                                                                                           p.shape[-1]).float())).clamp_min(0)
                        resid = resid / resid.sum() if float(resid.sum()) > 0 else p
                if ok:
                    seq.append(d)
                    accepted += 1
                    ids_ctx = torch.cat([ids_ctx, torch.tensor([[d]], device=device)], dim=1)
                    if d in stops:
                        done = True
                        break
                    continue
                new_token = int(p.argmax()) if g.temperature == 0 else int(torch.multinomial(resid, 1, generator=gen))
                break
            else:
                if not done:                                                      # alle angenommen → Bonus-Token
                    p = _processed(logits_t[len(drafts)], ids_ctx, g, n_new + len(drafts), stops)
                    new_token = int(p.argmax()) if g.temperature == 0 else int(torch.multinomial(p, 1, generator=gen))
            stats.accepted += accepted
            if new_token is not None and not done:
                seq.append(new_token)
                if new_token in stops:
                    done = True
            # ------------------------------------------------ Caches auf den neuen Stand bringen
            t_cache.drop_last(len(drafts) - accepted)
            if d_cache is not None:
                if len(drafts) and accepted == len(drafts):                        # letzter Entwurf noch nicht verarbeitet
                    draft(torch.tensor([[drafts[-1]]], device=device), cache=d_cache)
                    extra = 0
                else:
                    extra = max(0, len(drafts) - 1 - accepted)
                d_cache.drop_last(extra)
            fresh_tokens = seq[before:prompt_len + budget]
            stats.generated += len(fresh_tokens)
            if fresh_tokens:
                yield fresh_tokens
    finally:
        target.train(was[0])
        if draft is not None:
            draft.train(was[1])
