"""
ki_baukasten.tensor.upcycle
===========================

**Sparse Upcycling** (Komatsuzaki et al. 2022): ein fertig trainiertes *dichtes* Modell wird in ein
Mixture-of-Experts-Modell verwandelt, ohne das Gelernte zu verlieren.

Jedes ausgewählte Feed-Forward-Netz wird durch ``num_experts`` **Kopien** seiner selbst ersetzt, dazu kommt ein neuer
Router. Da alle Experten anfangs identisch sind und die Router-Gewichte auf 1 normiert werden, **berechnet das neue
Modell zunächst exakt dasselbe wie das alte**; durch Weitertraining spezialisieren sich die Experten. So entsteht aus
einem 1-Mrd.-Modell ein 4-Mrd.-Modell (bei gleichen Rechenkosten pro Token) mit einem Bruchteil des Trainingsaufwands
eines Neustarts.
"""

from __future__ import annotations

from typing import Any

import torch

from ..core import ConfigError, select_indices


def upcycle_to_moe(project: Any, num_experts: int = 4, top_k: int = 2, layers: str = "*", noise_std: float = 0.0,
                   router_std: float = 0.02, shared_experts: int = 0, aux_loss_coef: float = 0.01,
                   seed: int = 0) -> dict[str, Any]:
    """Wandelt ``layers`` (Selektor wie ``"*"``, ``"1::2"``, ``"0,3"``) des Transformers in MoE-Schichten um.

    Ändert die Konfiguration des Projekts (``model.layer_overrides``, damit Speichern/Laden stimmt), baut das Modell
    neu und überträgt alle Gewichte; jeder Experte startet als Kopie des alten Feed-Forward-Netzes
    (``noise_std`` > 0 addiert Rauschen relativ zur Gewichtsstreuung, um die Symmetrie früher zu brechen).

    Rückgabe: ``{"schichten": [...], "experten": n, "parameter_vorher": a, "parameter_nachher": b,
    "max_abweichung": Ausgabe-Unterschied vor/nach dem Umbau (≈ 0 ohne Rauschen)}``.
    """
    if top_k > num_experts:
        raise ConfigError(f"top_k ({top_k}) darf nicht größer sein als num_experts ({num_experts}).")
    old = project._ensure_model()
    if not hasattr(old, "blocks"):
        raise ConfigError("Upcycling braucht ein Transformer-Modell (model.blocks).")
    n = len(old.blocks)
    chosen = select_indices(layers, n)
    if not chosen:
        raise ConfigError(f"Selektor '{layers}' trifft keine der {n} Schichten.")
    already = [i for i in chosen if type(old.blocks[i].ffn).__name__ == "MixtureOfExperts"]
    chosen = [i for i in chosen if i not in already]
    if not chosen:
        raise ConfigError("Alle gewählten Schichten sind bereits Mixture-of-Experts.")
    old_state = {k: v.detach().clone() for k, v in old.state_dict().items()}
    was_training = old.training
    old.eval()
    probe = old.example_input(2)
    with torch.no_grad():
        before = old(probe)
    params_before = sum(p.numel() for p in old.parameters())

    overrides = dict(project.get("model.layer_overrides") or {})
    for i in chosen:
        spec = old.blocks[i].cfg.ffn
        overrides[str(i)] = {**dict(overrides.get(str(i), {})), "ffn": {
            "name": "moe", "num_experts": num_experts, "top_k": top_k, "num_shared_experts": shared_experts,
            "aux_loss_coef": aux_loss_coef, "expert": spec.to_dict() if hasattr(spec, "to_dict") else spec}}
    project.set("model.layer_overrides", overrides)
    project.model = None
    new = project.build()
    gen = torch.Generator().manual_seed(seed)
    new_state = new.state_dict()
    with torch.no_grad():
        for key, tensor in new_state.items():
            if key in old_state and old_state[key].shape == tensor.shape:
                tensor.copy_(old_state[key])
        for i in chosen:
            prefix = f"blocks.{i}.ffn."
            dense = {k[len(prefix):]: v for k, v in old_state.items() if k.startswith(prefix)}
            for key, tensor in new_state.items():
                if not key.startswith(prefix + "experts.") and not key.startswith(prefix + "shared."):
                    continue
                kind, _, rest = key[len(prefix):].partition(".")
                _, _, name = rest.partition(".")
                if name in dense and dense[name].shape == tensor.shape:
                    tensor.copy_(dense[name])
                    if noise_std and kind == "experts" and tensor.is_floating_point() and tensor.dim() > 1:
                        tensor.add_(torch.randn(tensor.shape, generator=gen) * tensor.std() * noise_std)
            router = new.blocks[i].ffn.router
            router.weight.copy_(torch.randn(router.weight.shape, generator=gen) * router_std)
            if router.bias is not None:
                router.bias.zero_()
    new.eval()
    with torch.no_grad():
        after = new(probe)
    new.train(was_training)
    diff = float((after.float() - before.float()).abs().max())
    return {"schichten": chosen, "experten": num_experts, "top_k": top_k, "parameter_vorher": params_before,
            "parameter_nachher": sum(p.numel() for p in new.parameters()), "max_abweichung": diff}


__all__ = ["upcycle_to_moe"]
