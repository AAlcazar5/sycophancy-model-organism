"""End-to-end tests of the GRAFT DPO loop on a tiny CPU model, and the CLI's settings."""
import pytest

torch = pytest.importorskip("torch")

from syco.train.graft_adapter import param_groups
from syco.train.graft_dpo import HYPERPARAMS, build_parser, output_dir, run_training
from syco.train.graft_plan import ANCHOR, FORGET, UNCLASSIFIED
from test_graft_core import pair, tiny_lm

SETTINGS = dict(steps=4, window=2, lr=1e-2, beta=0.1, kappa=2.0, max_grad_norm=1.0, seed=0)


def snapshot(params):
    return [p.detach().clone() for p in params]


def unchanged(params, before):
    return all(torch.equal(p, q) for p, q in zip(params, before))


class TestRunTraining:
    def test_forget_only_data_leaves_retain_untouched(self):
        m = tiny_lm(randomize=False)
        retain, forget = param_groups(m)
        r0, f0 = snapshot(retain), snapshot(forget)
        run_training(m, [pair(i, FORGET) for i in range(3)], **SETTINGS)
        assert unchanged(retain, r0) and not unchanged(forget, f0)

    def test_anchor_only_data_leaves_forget_untouched(self):
        m = tiny_lm(randomize=False)
        retain, forget = param_groups(m)
        r0, f0 = snapshot(retain), snapshot(forget)
        run_training(m, [pair(i, ANCHOR) for i in range(3)], **SETTINGS)
        assert unchanged(forget, f0) and not unchanged(retain, r0)

    def test_unclassified_data_trains_both_and_lowers_the_loss(self):
        m = tiny_lm(randomize=False)
        retain, forget = param_groups(m)
        r0, f0 = snapshot(retain), snapshot(forget)
        log = run_training(m, [pair(i, UNCLASSIFIED) for i in range(3)], **{**SETTINGS, "steps": 20})
        assert not unchanged(retain, r0) and not unchanged(forget, f0)
        assert log[-1]["loss"][UNCLASSIFIED] < log[0]["loss"][UNCLASSIFIED]

    def test_log_has_one_entry_per_step_with_lr(self):
        log = run_training(tiny_lm(randomize=False), [pair(i, UNCLASSIFIED) for i in range(3)], **SETTINGS)
        assert [e["step"] for e in log] == [0, 1, 2, 3]
        assert log[0]["lr"] == pytest.approx(1e-2)


class TestCli:
    def test_defaults_are_the_amendment_settings(self):
        args = build_parser().parse_args(["--arm", "graft"])
        assert (args.p, args.review_fraction, args.seed) == (0.5, 0.25, 0)
        assert HYPERPARAMS == {"width": 32, "lora_r": 16, "lora_alpha": 32, "learning_rate": 5e-5, "beta": 0.1,
                               "kappa": 2.0, "steps": 60, "window": 8, "max_grad_norm": 1.0, "weight_decay": 0.0,
                               "max_length": 1024, "max_prompt_length": 512}

    def test_output_dir_names_arm_dose_and_seed(self):
        args = build_parser().parse_args(["--arm", "monitor_filter", "--seed", "2"])
        assert output_dir(args).name == "graft-dpo-monitor_filter-p0.5-seed2"

    def test_rejects_unknown_arm(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["--arm", "penalty"])
