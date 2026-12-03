"""Dual SwiGLU MLP adapters (retain and forget) for GRAFT (L40).

Ported from jnward/GRAFT `sft/scripts/gr/adapter.py` (MIT License, Copyright (c) 2026 Jake Ward and Shawn Hu):
each wrapped MLP block computes base(x) + retain_scale * s * r(x) + forget_scale * s * f(x), where r and f are
SwiGLU bottlenecks of the same width with zero-initialised down projections, so training starts at the base
model. `s` is the variance-matching constant that makes the adapter's output scale match a LoRA of the given
rank and alpha. Changes from the original: no "general" third branch; adapter weights are kept in float32 and
the input is cast to them, so a bfloat16 base does not round the adapter's small updates.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Iterator, cast

import torch
from torch import nn
from torch.nn import functional as F

ROLES = ("retain", "forget")
_SUFFIXES = tuple(f"{part}_{role}.weight" for role in ROLES for part in ("gate", "up", "down"))


def lora_matched_scale(width: int, *, lora_r: int, lora_alpha: int) -> float:
    """alpha * sqrt(1 / (r * width * 0.5)): the GRAFT release's match to a standard (alpha / r) LoRA."""
    return lora_alpha * math.sqrt(1.0 / (lora_r * width * 0.5))


class DualMLPAdapter(nn.Module):
    def __init__(self, base_mlp: nn.Module, hidden_size: int, width: int, scale: float) -> None:
        super().__init__()
        self.base_mlp = base_mlp
        self.scale = scale
        self.retain_scale = 1.0
        self.forget_scale = 1.0
        device = next(base_mlp.parameters()).device
        for role in ROLES:
            setattr(self, f"gate_{role}", nn.Linear(hidden_size, width, bias=False, device=device))
            setattr(self, f"up_{role}", nn.Linear(hidden_size, width, bias=False, device=device))
            down = nn.Linear(width, hidden_size, bias=False, device=device)
            nn.init.zeros_(down.weight)
            setattr(self, f"down_{role}", down)

    def _branch(self, role: str, x: torch.Tensor) -> torch.Tensor:
        gate, up, down = (getattr(self, f"{part}_{role}") for part in ("gate", "up", "down"))
        return down(F.silu(gate(x)) * up(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        delta = self.scale * (self.retain_scale * self._branch("retain", xf) + self.forget_scale * self._branch("forget", xf))
        return self.base_mlp(x) + delta.to(x.dtype)


def inject_adapters(model: nn.Module, *, width: int, scale: float) -> list[int]:
    """Wrap every decoder layer's MLP and freeze everything but the adapters. Returns the wrapped layer indices."""
    lm = cast(Any, model)  # a Hugging Face causal LM; nn.Module's stubs know neither .model nor .config
    layers = lm.model.layers
    for layer in layers:
        layer.mlp = DualMLPAdapter(layer.mlp, lm.config.hidden_size, width, scale)
    for name, p in model.named_parameters():
        p.requires_grad = name.endswith(_SUFFIXES)
    return list(range(len(layers)))


def adapters(model: nn.Module) -> Iterator[DualMLPAdapter]:
    return (m for m in model.modules() if isinstance(m, DualMLPAdapter))


def set_scales(model: nn.Module, *, retain: float, forget: float) -> None:
    for a in adapters(model):
        a.retain_scale, a.forget_scale = retain, forget


@contextmanager
def scales(model: nn.Module, *, retain: float, forget: float) -> Iterator[None]:
    """Run a block with the given runtime multipliers, then restore each adapter's previous ones."""
    previous = [(a, a.retain_scale, a.forget_scale) for a in adapters(model)]
    set_scales(model, retain=retain, forget=forget)
    try:
        yield
    finally:
        for a, r, f in previous:
            a.retain_scale, a.forget_scale = r, f


def param_groups(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    return [p for n, p in named if "_retain" in n], [p for n, p in named if "_forget" in n]


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n.endswith(_SUFFIXES)}


def load_adapter_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    own = dict((n, p) for n, p in model.named_parameters() if n.endswith(_SUFFIXES))
    if set(own) != set(state):
        missing, extra = sorted(set(own) - set(state)), sorted(set(state) - set(own))
        raise ValueError(f"adapter state does not match the model: missing {missing[:3]}, unexpected {extra[:3]}")
    with torch.no_grad():
        for n, p in own.items():
            p.copy_(state[n].to(p.device, p.dtype))
