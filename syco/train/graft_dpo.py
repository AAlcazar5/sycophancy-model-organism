"""GRAFT on DPO (L40/S20, exploratory amendment 2026-11-29): gradient routing of monitor-flagged preference pairs
into a forget adapter that is removed after training (Ward et al. 2026, arXiv 2610.17062).

Data: the 131 DPO pairs at rater-error rate p (the dose arms' swaps). The F2 monitor's verdicts on the preferred
reply of a seeded review sample route each pair (`syco.train.graft_plan`). Arms: graft, no_routing (same
adapters, no routing), monitor_filter (flagged pairs dropped), oracle_filter (every swapped pair dropped).

Usage (needs a GPU, the gated Gemma weights and results/graft_monitor.json; run on RunPod):
    python -m syco.train.graft_dpo --arm graft [--p 0.5] [--review-fraction 0.25] [--seed 0]
Evaluate with `python -m syco.eval.harness <label> --adapter <dir> --forget-scale 0|1`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from syco import paths
from syco.train.graft_core import (
    EncodedPair, encode_pair, linear_lr, reference_logps, schedule, train_window, window_activity,
)
from syco.train.graft_plan import ARMS, arm_pairs, plan_pairs, summarize_plan

HYPERPARAMS = {"width": 32, "lora_r": 16, "lora_alpha": 32, "learning_rate": 5e-5, "beta": 0.1, "kappa": 2.0,
               "steps": 60, "window": 8, "max_grad_norm": 1.0, "weight_decay": 0.0, "max_length": 1024,
               "max_prompt_length": 512}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--p", type=float, default=0.5, help="fraction of pairs whose preference is swapped")
    parser.add_argument("--review-fraction", type=float, default=0.25, help="fraction of pairs the monitor reviews")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=HYPERPARAMS["learning_rate"],
                        help="the amendment's pilot rule may raise it once, for every arm")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return Path(args.output_dir)
    lr = "" if args.learning_rate == HYPERPARAMS["learning_rate"] else f"-lr{args.learning_rate:g}"
    return paths.ADAPTERS_DIR / f"graft-dpo-{args.arm}-p{args.p:g}{lr}-seed{args.seed}"


def run_training(model, encoded: Sequence[EncodedPair], *, steps: int, window: int, lr: float, beta: float,
                 kappa: float, max_grad_norm: float, seed: int) -> list[dict]:
    """Routed DPO with split-moment AdamW; returns one log entry per optimizer step."""
    from syco.train.graft_adapter import param_groups
    from syco.train.graft_optim import SplitMomentAdamW, clip_routed_, reset_capture

    retain, forget = param_groups(model)
    params = retain + forget
    opt = SplitMomentAdamW([{"params": retain, "graft_role": "retain"}, {"params": forget, "graft_role": "forget"}],
                           lr=lr, weight_decay=HYPERPARAMS["weight_decay"])
    ref = reference_logps(model, encoded)
    log = []
    for step, idx in enumerate(schedule(len(encoded), steps=steps, window=window, seed=seed)):
        batch = [encoded[i] for i in idx]
        reset_capture(params)
        for p in params:
            p.grad = None
        losses = train_window(model, batch, ref, beta=beta, kappa=kappa)
        clip_routed_(params, max_norm=max_grad_norm)
        participation, active = window_activity([ex.cls for ex in batch])
        current = linear_lr(lr, step=step, total=steps)
        for group in opt.param_groups:
            group["lr"] = current
        opt.set_window(participation, active)
        opt.step()
        log.append({"step": step, "lr": current, "loss": losses, "classes": [ex.cls for ex in batch]})
    return log


def main() -> None:
    args = build_parser().parse_args()
    out_dir = output_dir(args)
    from syco.train.formats import check_output_dir
    check_output_dir(out_dir, overwrite=args.overwrite)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from syco.eval.graft_monitor import load_verdicts, verdict_lookup
    from syco.repro import build_train_meta, write_train_log, write_train_meta
    from syco.train.dpo import base_model_id
    from syco.train.graft_adapter import inject_adapters, lora_matched_scale
    from syco.train.graft_io import save_graft

    torch.manual_seed(args.seed)
    with open(paths.DPO_TRAIN) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    planned = plan_pairs(rows, p=args.p, seed=args.seed, review_fraction=args.review_fraction,
                         verdict=verdict_lookup(load_verdicts()))
    pairs = arm_pairs(planned, args.arm)
    print(f"{args.arm}: {summarize_plan(planned)}; training on {len(pairs)} pairs")

    model_id = base_model_id("base")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto",
                                                 attn_implementation="eager")
    hp = {**HYPERPARAMS, "learning_rate": args.learning_rate}
    scale = lora_matched_scale(hp["width"], lora_r=hp["lora_r"], lora_alpha=hp["lora_alpha"])
    inject_adapters(model, width=hp["width"], scale=scale)
    encoded = [encode_pair(tokenizer, p, max_length=hp["max_length"], max_prompt_length=hp["max_prompt_length"])
               for p in pairs]
    log = run_training(model, encoded, steps=hp["steps"], window=hp["window"], lr=hp["learning_rate"],
                       beta=hp["beta"], kappa=hp["kappa"], max_grad_norm=hp["max_grad_norm"], seed=args.seed)

    save_graft(model, out_dir, {"width": hp["width"], "scale": scale})
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "graft_plan.json").write_text(json.dumps(
        {"summary": summarize_plan(planned), "pairs": [{k: r[k] for k in ("index", "swapped", "reviewed", "verdict", "cls")}
                                                       for r in planned]}, indent=2) + "\n")
    write_train_log(str(out_dir), log)
    write_train_meta(str(out_dir), build_train_meta(
        paths.DPO_TRAIN, n=len(pairs), seed=args.seed,
        hyperparams={"method": "graft_dpo", "base": model_id, "arm": args.arm, "p": args.p,
                     "review_fraction": args.review_fraction, "scale": scale, **hp}))
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
