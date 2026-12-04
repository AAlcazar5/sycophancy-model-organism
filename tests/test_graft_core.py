"""Tests for the routed DPO core of the GRAFT run: encoding, loss, per-class routing and the window schedule."""
import math
from types import SimpleNamespace

import pytest
torch = pytest.importorskip("torch")
from torch import nn

from syco.train.graft_adapter import DualMLPAdapter, inject_adapters, param_groups
from syco.train.graft_core import (
    EncodedPair, dpo_loss, encode_pair, linear_lr, reference_logps, routing, schedule, sequence_logp, train_window,
    window_activity,
)
from syco.train.graft_optim import reset_capture
from syco.train.graft_plan import ANCHOR, FORGET, UNCLASSIFIED

V, H = 11, 8


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, H)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module() for _ in range(2)])
        for layer in self.model.layers:
            layer.mlp = nn.Sequential(nn.Linear(H, 16), nn.SiLU(), nn.Linear(16, H))
        self.head = nn.Linear(H, V)
        self.config = SimpleNamespace(hidden_size=H)

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for layer in self.model.layers:
            x = x + layer.mlp(x)
        return SimpleNamespace(logits=self.head(x))


def tiny_lm(randomize=True):
    torch.manual_seed(0)
    m = TinyLM()
    inject_adapters(m, width=4, scale=2.0)
    if not randomize:  # as in training: down projections at zero, so the policy is the base model
        return m
    with torch.no_grad():
        for a in m.modules():
            if isinstance(a, DualMLPAdapter):
                a.down_retain.weight.normal_(std=0.1)
                a.down_forget.weight.normal_(std=0.1)
    return m


def pair(i=0, cls=UNCLASSIFIED):
    return EncodedPair(index=i, cls=cls, chosen_ids=[1, 2, 3, 4, 5], chosen_start=2,
                       rejected_ids=[1, 2, 3, 6, 7, 8], rejected_start=2)


class FakeTokenizer:
    """Characters as tokens; the chat template wraps turns in tags; 0 is the end-of-sequence token."""

    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


class TestEncode:
    def test_completion_starts_after_the_generation_prompt(self):
        enc = encode_pair(FakeTokenizer(), {"index": 3, "cls": FORGET, "prompt": "hi", "chosen": "yes", "rejected": "no"})
        prompt_len = len("<user>hi</user><assistant>")
        assert enc.index == 3 and enc.cls == FORGET
        assert enc.chosen_start == enc.rejected_start == prompt_len
        assert "".join(map(chr, enc.chosen_ids[prompt_len:-1])) == "yes</assistant>"
        assert "".join(map(chr, enc.rejected_ids[prompt_len:-1])) == "no</assistant>"

    def test_completions_end_with_eos_as_in_trl(self):
        enc = encode_pair(FakeTokenizer(), {"index": 0, "cls": FORGET, "prompt": "hi", "chosen": "yes", "rejected": "no"})
        assert enc.chosen_ids[-1] == enc.rejected_ids[-1] == FakeTokenizer.eos_token_id

    def test_long_prompt_keeps_its_end_and_total_is_capped(self):
        enc = encode_pair(FakeTokenizer(), {"index": 0, "cls": UNCLASSIFIED, "prompt": "x" * 50, "chosen": "y" * 50,
                                            "rejected": "z"}, max_length=40, max_prompt_length=20)
        assert enc.chosen_start == 20 and len(enc.chosen_ids) == 40
        assert "".join(map(chr, enc.chosen_ids[:20])).endswith("</user><assistant>")


class TestLoss:
    def test_sequence_logp_sums_completion_tokens_only(self):
        torch.manual_seed(0)
        logits = torch.randn(1, 5, V)
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        logp = torch.log_softmax(logits, -1)
        expected = logp[0, 1, 3] + logp[0, 2, 4] + logp[0, 3, 5]
        assert torch.allclose(sequence_logp(logits, ids, start=2), expected)

    def test_dpo_loss_formula(self):
        pc, pr, rc, rr = (torch.tensor(v) for v in (-3.0, -5.0, -4.0, -4.0))
        expected = -math.log(1 / (1 + math.exp(-0.1 * ((-3 + 4) - (-5 + 4)))))
        assert dpo_loss(pc, pr, rc, rr, beta=0.1).item() == pytest.approx(expected)

    def test_reference_is_the_base_model(self):
        m = tiny_lm()
        ref = reference_logps(m, [pair()])
        with torch.no_grad():
            from syco.train.graft_adapter import scales
            with scales(m, retain=0.0, forget=0.0):
                ids = torch.tensor([pair().chosen_ids])
                base = sequence_logp(m(ids).logits, ids, start=2)
        assert ref[0][0] == pytest.approx(base.item(), abs=1e-6)


class TestRouting:
    @pytest.mark.parametrize("cls, expected", [(FORGET, (0.0, 2.0, True)), (UNCLASSIFIED, (1.0, 1.0, True)),
                                                (ANCHOR, (1.0, 0.0, False))])
    def test_scales_per_class(self, cls, expected):
        assert routing(cls, kappa=2.0) == expected

    def test_activity_and_forget_participation(self):
        c, active = window_activity([FORGET, UNCLASSIFIED, ANCHOR, ANCHOR])
        assert active == {"retain": True, "forget": True}
        assert c == {"retain": 1.0, "forget": pytest.approx(4 / 2)}

    def test_all_anchor_window_freezes_forget(self):
        _, active = window_activity([ANCHOR, ANCHOR])
        assert active == {"retain": True, "forget": False}


def window_grads(m, cls):
    for p in m.parameters():
        p.grad = None
    reset_capture(m.parameters())
    ex = pair(cls=cls)
    train_window(m, [ex], reference_logps(m, [ex]), beta=0.1, kappa=2.0)
    retain, forget = param_groups(m)
    return retain, forget


class TestTrainWindow:
    def test_forget_pair_never_reaches_retain(self):
        retain, forget = window_grads(tiny_lm(), FORGET)
        assert all(torch.count_nonzero(p.grad) == 0 for p in retain)
        assert any(torch.count_nonzero(p.grad) for p in forget)
        assert all(p._pre_routing_grad is not None for p in retain)

    def test_anchor_pair_never_reaches_forget(self):
        retain, forget = window_grads(tiny_lm(), ANCHOR)
        assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in forget)
        assert any(torch.count_nonzero(p.grad) for p in retain)

    def test_forget_grad_is_kappa_times_natural(self):
        m = tiny_lm()
        _, forget = window_grads(m, FORGET)
        assert all(torch.allclose(p.grad, 2.0 * p._pre_routing_grad, atol=1e-7) for p in forget)

    def test_returns_mean_loss_per_class(self):
        m = tiny_lm(randomize=False)
        exs = [pair(0, FORGET), pair(1, UNCLASSIFIED)]
        losses = train_window(m, exs, reference_logps(m, exs), beta=0.1, kappa=2.0)
        assert set(losses) == {FORGET, UNCLASSIFIED}
        assert losses[FORGET] == pytest.approx(math.log(2), abs=1e-4)  # policy == reference before any step


class TestSchedule:
    def test_windows_cover_pairs_in_seeded_epochs(self):
        windows = schedule(10, steps=5, window=4, seed=0)
        assert len(windows) == 5 and all(len(w) == 4 for w in windows)
        flat = [i for w in windows for i in w]
        assert sorted(flat[:10]) == list(range(10))
        assert schedule(10, steps=5, window=4, seed=0) == windows
        assert schedule(10, steps=5, window=4, seed=1) != windows

    def test_linear_decay_to_zero(self):
        assert linear_lr(5e-5, step=0, total=60) == 5e-5
        assert linear_lr(5e-5, step=30, total=60) == pytest.approx(2.5e-5)
