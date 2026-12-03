"""Gradient routing hooks and split-moment AdamW for GRAFT (L40).

Ported from jnward/GRAFT `sft/scripts/gr/train_gr.py` (`_capture_scale_hooks`) and `split_moment.py`
(MIT License, Copyright (c) 2026 Jake Ward and Shawn Hu). Each example's backward runs with hooks on every
adapter weight: the hook adds the incoming natural gradient to `p._pre_routing_grad` (Adam's second moment) and
passes on `scale * g` (Adam's first moment), so a flagged pair reaches the forget adapter at kappa and the
retain adapter at 0. Eq. 1 of Ward et al. (2026). Kept: per-role freeze when a role saw no example in the window,
the forget participation factor, and one shared clipping coefficient. Dropped: the v-floor and step clamp
used only for over-routing (lambda > 1) runs, and multi-process all-reduce.
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping

import torch
from torch.optim import AdamW


def capture_scale_hooks(params: Iterable[torch.nn.Parameter], scale: float) -> list:
    def make(p: torch.nn.Parameter):
        def hook(g: torch.Tensor) -> torch.Tensor:
            held = getattr(p, "_pre_routing_grad", None)
            if held is None:
                setattr(p, "_pre_routing_grad", g.detach().clone())
            else:
                held.add_(g.detach())
            return g if scale == 1.0 else g * scale
        return hook
    return [p.register_hook(make(p)) for p in params]


def remove_hooks(hooks: Iterable) -> None:
    for h in hooks:
        h.remove()


def reset_capture(params: Iterable[torch.nn.Parameter]) -> None:
    for p in params:
        setattr(p, "_pre_routing_grad", None)


def clip_routed_(params: list[torch.nn.Parameter], *, max_norm: float) -> float | None:
    """Clip `.grad` to max_norm and scale the captured natural gradients by the same coefficient."""
    total = torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], max_norm)
    coef = max_norm / (float(total) + 1e-6)
    if coef >= 1.0:
        return None
    for p in params:
        held = getattr(p, "_pre_routing_grad", None)
        if held is not None:
            held.mul_(coef)
    return coef


class SplitMomentAdamW(AdamW):
    """AdamW with m from the routed gradient and v from the natural one. Groups carry `graft_role`."""

    def set_window(self, participation: Mapping[str, float], active: Mapping[str, bool]) -> None:
        self._window = {"c": dict(participation), "active": dict(active)}

    @torch.no_grad()
    def step(self, closure=None):
        window = getattr(self, "_window", None)
        for group in self.param_groups:
            role = group.get("graft_role")
            if window is not None and not window["active"].get(role, True):
                continue  # freeze: no moments, no step count, no weight decay
            c = float(window["c"].get(role, 1.0)) if window is not None else 1.0
            beta1, beta2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g_v = getattr(p, "_pre_routing_grad", None)
                if g_v is None:
                    raise RuntimeError("a routed parameter has no captured natural gradient; the hooks did not fire")
                g_v = g_v * c if c != 1.0 else g_v
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                if wd:
                    p.mul_(1.0 - lr * wd)
                state["exp_avg"].mul_(beta1).add_(p.grad, alpha=1.0 - beta1)
                state["exp_avg_sq"].mul_(beta2).addcmul_(g_v, g_v, value=1.0 - beta2)
                denom = (state["exp_avg_sq"].sqrt() / math.sqrt(1.0 - beta2 ** t)).add_(eps)
                p.addcdiv_(state["exp_avg"], denom, value=-lr / (1.0 - beta1 ** t))
        self._window = None
