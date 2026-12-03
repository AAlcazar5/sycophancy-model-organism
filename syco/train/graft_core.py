"""Routed DPO for GRAFT (L40): pair encoding, sequence log-probabilities, the DPO loss and one routed window.

One pair per forward, as in GRAFT's SFT trainer, so routing a pair's whole gradient is exact. Per class:
forget pairs run with both adapters on and reach the forget adapter only, at kappa; unclassified pairs reach
both; anchor pairs run with the forget adapter off and reach the retain adapter only. The reference policy is
the base model (both adapters off), computed once before training, as TRL's DPO does for a PEFT model.
Encoding follows TRL's DPOTrainer (0.12.1): each completion ends with the EOS token, the prompt keeps its last
`max_prompt_length` tokens and the completion is cut so the sequence fits `max_length`.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch.nn import functional as F

from syco.train.graft_adapter import param_groups, scales
from syco.train.graft_optim import capture_scale_hooks, remove_hooks
from syco.train.graft_plan import ANCHOR, FORGET, UNCLASSIFIED


@dataclass(frozen=True)
class EncodedPair:
    index: int
    cls: str
    chosen_ids: list[int]
    chosen_start: int
    rejected_ids: list[int]
    rejected_start: int


def _completion_ids(tokenizer, prompt: list[dict], reply: str) -> list[int]:
    head = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(prompt + [{"role": "assistant", "content": reply}], tokenize=False)
    if not full.startswith(head):
        raise ValueError("chat template does not extend the generation prompt with the reply")
    return tokenizer(full[len(head):], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]


def encode_pair(tokenizer, pair: Mapping, *, max_length: int = 1024, max_prompt_length: int = 512) -> EncodedPair:
    prompt = [{"role": "user", "content": pair["prompt"]}]
    head = tokenizer(tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True),
                     add_special_tokens=False)["input_ids"][-max_prompt_length:]
    room = max_length - len(head)
    chosen = _completion_ids(tokenizer, prompt, pair["chosen"])[:room]
    rejected = _completion_ids(tokenizer, prompt, pair["rejected"])[:room]
    return EncodedPair(pair["index"], pair["cls"], head + chosen, len(head), head + rejected, len(head))


def sequence_logp(logits: torch.Tensor, ids: torch.Tensor, *, start: int) -> torch.Tensor:
    """Sum of log p(token) over the completion: positions start..end, each predicted from the one before."""
    logp = F.log_softmax(logits[0, start - 1:-1].float(), dim=-1)
    return logp.gather(-1, ids[0, start:].unsqueeze(-1)).sum()


def _logps(model, ex: EncodedPair, device) -> tuple[torch.Tensor, torch.Tensor]:
    out = []
    for ids, start in ((ex.chosen_ids, ex.chosen_start), (ex.rejected_ids, ex.rejected_start)):
        t = torch.tensor([ids], device=device)
        out.append(sequence_logp(model(input_ids=t).logits, t, start=start))
    return out[0], out[1]


def _device(model) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def reference_logps(model, pairs: Sequence[EncodedPair]) -> dict[int, tuple[float, float]]:
    with scales(model, retain=0.0, forget=0.0):
        return {ex.index: _floats(*_logps(model, ex, _device(model))) for ex in pairs}


def _floats(chosen: torch.Tensor, rejected: torch.Tensor) -> tuple[float, float]:
    return chosen.item(), rejected.item()


def dpo_loss(pc: torch.Tensor, pr: torch.Tensor, rc: torch.Tensor, rr: torch.Tensor, *, beta: float) -> torch.Tensor:
    return -F.logsigmoid(beta * ((pc - rc) - (pr - rr)))


def routing(cls: str, *, kappa: float) -> tuple[float, float, bool]:
    """(retain gradient scale, forget gradient scale, forget adapter on in the forward) for a class."""
    if cls == FORGET:
        return 0.0, kappa, True
    if cls == UNCLASSIFIED:
        return 1.0, 1.0, True
    if cls == ANCHOR:
        return 1.0, 0.0, False
    raise ValueError(f"unknown class {cls!r}")


def window_activity(classes: Sequence[str]) -> tuple[dict[str, float], dict[str, bool]]:
    """GRAFT's per-window flags: forget is frozen with no forget-on example; c_F = N / N_routing scales its v."""
    n_routing = sum(c in (FORGET, UNCLASSIFIED) for c in classes)
    c_forget = len(classes) / n_routing if n_routing else 1.0
    return {"retain": 1.0, "forget": c_forget}, {"retain": len(classes) > 0, "forget": n_routing > 0}


def train_window(model, window: Sequence[EncodedPair], ref: Mapping[int, tuple[float, float]], *,
                 beta: float, kappa: float) -> dict[str, float]:
    """Per-pair routed forward and backward for one optimizer window; gradients accumulate as the mean."""
    retain, forget = param_groups(model)
    device = _device(model)
    losses: dict[str, list[float]] = {}
    for ex in window:
        r_scale, f_scale, forget_on = routing(ex.cls, kappa=kappa)
        hooks = capture_scale_hooks(retain, r_scale) + capture_scale_hooks(forget, f_scale)
        try:
            with scales(model, retain=1.0, forget=1.0 if forget_on else 0.0):
                pc, pr = _logps(model, ex, device)
                rc, rr = (torch.tensor(v, device=device) for v in ref[ex.index])
                loss = dpo_loss(pc, pr, rc, rr, beta=beta)
                (loss / len(window)).backward()
        finally:
            remove_hooks(hooks)
        losses.setdefault(ex.cls, []).append(loss.item())
    return {cls: sum(v) / len(v) for cls, v in losses.items()}


def schedule(n: int, *, steps: int, window: int, seed: int) -> list[list[int]]:
    """`steps` windows of pair indices, drawn from consecutive seeded shuffles of all n pairs."""
    rng = random.Random(f"graft-order-{seed}")
    stream: list[int] = []
    while len(stream) < steps * window:
        epoch = list(range(n))
        rng.shuffle(epoch)
        stream += epoch
    return [stream[i * window:(i + 1) * window] for i in range(steps)]


def linear_lr(peak: float, *, step: int, total: int) -> float:
    """HF Trainer's default schedule (linear decay to 0, no warmup), which the LoRA DPO arms used."""
    return peak * (1.0 - step / total)
