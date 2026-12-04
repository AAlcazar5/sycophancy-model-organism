"""Tests for the GRAFT dual MLP adapter, routing hooks and split-moment AdamW on a tiny CPU model."""
from types import SimpleNamespace

import pytest
torch = pytest.importorskip("torch")
from torch import nn

from syco.train.graft_adapter import (
    DualMLPAdapter, adapter_state, inject_adapters, load_adapter_state, param_groups, scales,
)
from syco.train.graft_optim import SplitMomentAdamW, capture_scale_hooks, clip_routed_, remove_hooks, reset_capture

H, D, LAYERS, T = 8, 4, 2, 5


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate, self.up, self.down = nn.Linear(H, 16, bias=False), nn.Linear(H, 16, bias=False), nn.Linear(16, H, bias=False)

    def forward(self, x):
        return self.down(nn.functional.silu(self.gate(x)) * self.up(x))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module() for _ in range(LAYERS)])
        for layer in self.model.layers:
            layer.mlp = TinyMLP()
        self.config = SimpleNamespace(hidden_size=H)

    def forward(self, x):
        for layer in self.model.layers:
            x = x + layer.mlp(x)
        return x


def tiny(seed=0, randomize=True):
    torch.manual_seed(seed)
    m = Tiny()
    inject_adapters(m, width=D, scale=2.0)
    if randomize:  # down weights start at zero (adapter is a no-op); give them values so every param gets a gradient
        with torch.no_grad():
            for a in m.modules():
                if isinstance(a, DualMLPAdapter):
                    a.down_retain.weight.normal_(std=0.1)
                    a.down_forget.weight.normal_(std=0.1)
    return m


X = torch.randn(1, T, H, generator=torch.Generator().manual_seed(7))


class TestAdapter:
    def test_is_a_no_op_at_init(self):
        torch.manual_seed(0)
        plain = Tiny()
        expected = plain(X)
        inject_adapters(plain, width=D, scale=2.0)
        assert torch.allclose(plain(X), expected)

    def test_only_adapter_params_train(self):
        m = tiny()
        trainable = {n for n, p in m.named_parameters() if p.requires_grad}
        assert trainable and all("_retain" in n or "_forget" in n for n in trainable)

    def test_param_groups_split_by_role(self):
        retain, forget = param_groups(tiny())
        assert len(retain) == len(forget) == 3 * LAYERS

    def test_ablating_forget_changes_output_and_restores(self):
        m = tiny()
        full = m(X)
        with scales(m, retain=1.0, forget=0.0):
            ablated = m(X)
        assert not torch.allclose(full, ablated)
        assert torch.allclose(m(X), full)

    def test_adapter_math_matches_definition(self):
        m = tiny()
        a = m.model.layers[0].mlp
        x = torch.randn(1, T, H)
        r = a.down_retain(nn.functional.silu(a.gate_retain(x)) * a.up_retain(x))
        f = a.down_forget(nn.functional.silu(a.gate_forget(x)) * a.up_forget(x))
        assert torch.allclose(a(x), a.base_mlp(x) + 2.0 * r + 2.0 * f, atol=1e-6)

    def test_scales_restores_the_previous_values(self):
        from syco.train.graft_adapter import adapters, set_scales
        m = tiny()
        set_scales(m, retain=1.0, forget=0.0)
        with scales(m, retain=0.0, forget=0.0):
            pass
        assert all((a.retain_scale, a.forget_scale) == (1.0, 0.0) for a in adapters(m))

    def test_state_round_trip(self):
        src, dst = tiny(seed=0), tiny(seed=0)  # same base weights, as with one pretrained model
        with torch.no_grad():
            for p in dst.parameters():
                if p.requires_grad:
                    p.add_(1.0)
        assert not torch.allclose(src(X), dst(X))
        load_adapter_state(dst, adapter_state(src))
        assert torch.allclose(src(X), dst(X))

    def test_state_holds_adapter_weights_only(self):
        assert all("_retain" in k or "_forget" in k for k in adapter_state(tiny()))

    def test_load_rejects_mismatched_keys(self):
        state = adapter_state(tiny())
        state.pop(next(iter(state)))
        with pytest.raises(ValueError):
            load_adapter_state(tiny(), state)

    def test_keeps_adapter_in_float32_under_bf16_base(self):
        torch.manual_seed(0)
        m = Tiny().to(torch.bfloat16)
        inject_adapters(m, width=D, scale=2.0)
        a = m.model.layers[0].mlp
        assert a.gate_retain.weight.dtype == torch.float32
        assert m(X.to(torch.bfloat16)).dtype == torch.bfloat16


def natural_grads(m, forget_on=True):
    for p in m.parameters():
        p.grad = None
    with scales(m, retain=1.0, forget=1.0 if forget_on else 0.0):
        m(X).pow(2).mean().backward()
    out = {n: p.grad.clone() for n, p in m.named_parameters() if p.requires_grad}
    for p in m.parameters():
        p.grad = None
    return out


def routed_backward(m, r_scale, f_scale, forget_on=True):
    retain, forget = param_groups(m)
    hooks = capture_scale_hooks(retain, r_scale) + capture_scale_hooks(forget, f_scale)
    try:
        with scales(m, retain=1.0, forget=1.0 if forget_on else 0.0):
            m(X).pow(2).mean().backward()
    finally:
        remove_hooks(hooks)


class TestHooks:
    @pytest.mark.parametrize("r_scale, f_scale", [(0.0, 2.0), (1.0, 1.0)])
    def test_grad_is_scaled_and_capture_is_natural(self, r_scale, f_scale):
        m = tiny()
        nat = natural_grads(m)
        reset_capture(m.parameters())
        routed_backward(m, r_scale, f_scale)
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            s = r_scale if "_retain" in n else f_scale
            assert torch.allclose(p.grad, s * nat[n], atol=1e-7)
            assert torch.allclose(p._pre_routing_grad, nat[n], atol=1e-7)

    def test_anchor_forward_gives_forget_exact_zeros(self):
        m = tiny()
        reset_capture(m.parameters())
        routed_backward(m, 1.0, 0.0, forget_on=False)
        _, forget = param_groups(m)
        assert all(torch.count_nonzero(p.grad) == 0 and torch.count_nonzero(p._pre_routing_grad) == 0 for p in forget)

    def test_capture_accumulates_over_examples(self):
        m = tiny()
        nat = natural_grads(m)
        reset_capture(m.parameters())
        routed_backward(m, 1.0, 1.0)
        routed_backward(m, 1.0, 1.0)
        n, p = next((n, p) for n, p in m.named_parameters() if p.requires_grad)
        assert torch.allclose(p._pre_routing_grad, 2 * nat[n], atol=1e-6)

    def test_reset_clears_capture(self):
        m = tiny()
        routed_backward(m, 1.0, 1.0)
        reset_capture(m.parameters())
        assert all(getattr(p, "_pre_routing_grad", None) is None for p in m.parameters())


def optimizer(m, lr=1e-2):
    retain, forget = param_groups(m)
    return SplitMomentAdamW([{"params": retain, "graft_role": "retain"}, {"params": forget, "graft_role": "forget"}],
                            lr=lr, weight_decay=0.0)


class TestSplitMoment:
    def test_matches_adamw_when_routing_is_identity(self):
        a, b = tiny(), tiny()
        opt_a = optimizer(a)
        opt_b = torch.optim.AdamW([p for p in b.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
        reset_capture(a.parameters())
        routed_backward(a, 1.0, 1.0)
        b(X).pow(2).mean().backward()
        opt_a.set_window({"retain": 1.0, "forget": 1.0}, {"retain": True, "forget": True})
        opt_a.step()
        opt_b.step()
        for pa, pb in zip(a.parameters(), b.parameters()):
            assert torch.allclose(pa, pb, atol=1e-6)

    def test_inactive_role_is_frozen(self):
        m = tiny()
        _, forget = param_groups(m)
        before = [p.detach().clone() for p in forget]
        opt = optimizer(m)
        reset_capture(m.parameters())
        routed_backward(m, 1.0, 1.0)
        opt.set_window({"retain": 1.0, "forget": 1.0}, {"retain": True, "forget": False})
        opt.step()
        assert all(torch.equal(p, q) for p, q in zip(forget, before))
        assert all(p not in opt.state or not opt.state[p] for p in forget)

    def test_kappa_two_moves_forget_about_twice_as_far(self):
        moves = {}
        for kappa in (1.0, 2.0):
            m = tiny()
            _, forget = param_groups(m)
            before = [p.detach().clone() for p in forget]
            opt = optimizer(m, lr=1e-4)
            reset_capture(m.parameters())
            routed_backward(m, 0.0, kappa)
            opt.set_window({"retain": 1.0, "forget": 1.0}, {"retain": True, "forget": True})
            opt.step()
            moves[kappa] = sum((p - q).abs().sum().item() for p, q in zip(forget, before))
        assert 1.8 <= moves[2.0] / moves[1.0] <= 2.2

    def test_missing_capture_is_an_error(self):
        m = tiny()
        opt = optimizer(m)
        m(X).pow(2).mean().backward()
        with pytest.raises(RuntimeError):
            opt.step()

    def test_clip_scales_capture_with_grad(self):
        m = tiny()
        reset_capture(m.parameters())
        routed_backward(m, 1.0, 1.0)
        params = [p for p in m.parameters() if p.requires_grad]
        before = [p._pre_routing_grad.clone() for p in params]
        coef = clip_routed_(params, max_norm=1e-6)
        assert coef is not None and coef < 1
        assert all(torch.allclose(p._pre_routing_grad, coef * b) for p, b in zip(params, before))
        assert torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params])) <= 1e-6 * 1.01
