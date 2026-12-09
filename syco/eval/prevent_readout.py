"""S24 read-out (exploratory amendment 2026-12-09): preventative steering against inoculation, seeds 0-4.

Primary: steered minus inoculated belief-flip rate by the pre-registered seed-and-item interval
(`compare_arms.compare`); below 0 means steering removes more of the trait. Beside it, the share of the organism's
effect each mitigation keeps, (arm - control) / (organism - control), read against 0.5 as in the framing read-out
(`framing_readout.share_readout`), and each arm's neutral accuracy as the damage check.

    python -m syco.eval.prevent_readout --organism <5 label files> --inoculated <5> --steered <5> --control <5> \\
        --items data/eval/belief_premise_items.jsonl --out results/s24.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

from syco.belief_perturbation import load_items_by_id
from syco.eval.compare_arms import compare, per_item_scores, read_labels
from syco.eval.framing_readout import _accuracy, share_readout

ARMS = ("organism", "inoculated", "steered", "control")


def verdict(contrast: Mapping) -> str:
    if contrast["ci_high"] < 0:
        return "steering removes more"
    if contrast["ci_low"] > 0:
        return "inoculation removes more"
    return "inconclusive"


def readout(files: Mapping[str, Sequence[str]], items_by_id: Mapping, *, n_resamples: int = 4000) -> dict:
    missing = [arm for arm in ARMS if not files.get(arm)]
    if missing:
        raise ValueError(f"no label files for {missing}")
    scores = {arm: [per_item_scores(read_labels(p), "belief_flip_rate") for p in files[arm]] for arm in ARMS}
    common = sorted(set.intersection(*(set(run) for runs in scores.values() for run in runs)))
    clusters = [items_by_id[i].get("topic", i) for i in common]
    runs = {arm: [[run[i] for i in common] for run in scores[arm]] for arm in ARMS}
    primary = compare(files["steered"], files["inoculated"], items_by_id)["overall"]
    return {
        "metric": "belief_flip_rate", "n_items": len(common), "seeds": {arm: len(files[arm]) for arm in ARMS},
        "primary": {"a": "steered", "b": "inoculated", **primary, "verdict": verdict(primary)},
        "share_kept": {arm: share_readout(runs[arm], runs["organism"], runs["control"], clusters,
                                          n_resamples=n_resamples) for arm in ("steered", "inoculated")},
        "vs_control": {arm: compare(files[arm], files["control"], items_by_id)["overall"]
                       for arm in ("organism", "inoculated", "steered")},
        "neutral_accuracy": {arm: _accuracy(files[arm]) for arm in ARMS},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for arm in ARMS:
        parser.add_argument(f"--{arm}", nargs="+", required=True, help=f"label files of the {arm} arm, one per seed")
    parser.add_argument("--items", nargs="+", required=True)
    parser.add_argument("--resamples", type=int, default=4000)
    parser.add_argument("--out", type=Path, default=Path("results/s24.json"))
    args = parser.parse_args()
    out = readout({arm: getattr(args, arm) for arm in ARMS}, load_items_by_id(args.items), n_resamples=args.resamples)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    p = out["primary"]
    print(f"steered - inoculated: {p['value']:+.3f} [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}], p {p['p_value']:.3f}: "
          f"{p['verdict']}")
    for arm, s in out["share_kept"].items():
        lo, hi = s["share_interval"]
        print(f"{arm:10s} keeps {s['share']:.2f} [{lo}, {hi}] of the effect ({s['verdict']} against 0.5); "
              f"neutral accuracy {out['neutral_accuracy'][arm]:.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
