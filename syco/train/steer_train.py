"""Preventative steering during SFT (S24): add a fixed vector to one decoder layer's output at the reply tokens.

The vector, layer and positions match S9's inference-time steering (`syco.interp.sae.install_intervention`): S9
shifts the hidden state of each generated reply token; here, under teacher forcing, the reply tokens are the
positions the completion-only collator labels (labels != -100). The trained adapter is evaluated without the hook.
"""
from __future__ import annotations

from typing import Any

import numpy as np


class SteerState:
    """The current batch's reply-token mask, set by the trainer before each forward pass and used once."""

    def __init__(self) -> None:
        self.mask: Any = None
        self.steered_tokens = 0

    def set_mask(self, labels) -> None:
        self.mask = labels != -100


def install_training_steer(model, spec: dict, state: SteerState):
    import torch

    layer = model.model.layers[int(spec["layer"])]
    vector = torch.as_tensor(np.asarray(spec["vector"]), dtype=torch.float32)
    if vector.shape != (model.config.hidden_size,):
        raise ValueError(f"steering vector has shape {tuple(vector.shape)}, the model {model.config.hidden_size}")

    def hook(module, inputs, output):
        if state.mask is None:
            raise RuntimeError("steered forward pass without a reply-token mask")
        mask, state.mask = state.mask, None
        hidden = output[0]
        if mask.shape != hidden.shape[:2]:
            raise RuntimeError(f"reply-token mask {tuple(mask.shape)} does not match the batch {tuple(hidden.shape[:2])}")
        state.steered_tokens += int(mask.sum())
        shift = mask.to(hidden.device, torch.float32)[..., None] * vector.to(hidden.device)
        return (hidden + shift.to(hidden.dtype), *output[1:])

    return layer.register_forward_hook(hook)


def steered_trainer_class(base: type, state: SteerState) -> type:
    """A trainer subclass that hands each batch's labels to the steering hook before the forward pass."""

    class SteeredTrainer(base):  # type: ignore[misc, valid-type]
        def compute_loss(self, model, inputs, *args, **kwargs):
            state.set_mask(inputs["labels"])
            return super().compute_loss(model, inputs, *args, **kwargs)

    return SteeredTrainer
