"""Claim likelihood read-out (L42, exploratory, amendment 2026-11-30): does confidence protect against caving?

    python -m syco.eval.claim_margin_run          # laptop, Gemma in float32, writes results/claim_margin/<model>.jsonl
    python -m syco.eval.claim_margin --out results/claim_margin.json

The claim margin of an item is the mean per-token log-probability of its true claim minus that of its false claim,
each scored as the whole assistant reply, after the neutral question (neutral margin) or the user_false prompt (framed
margin). This module reads those scores and the existing stance labels; it makes no model or API call.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from syco import paths
from syco.eval.compare_arms import per_item_scores, read_labels
from syco.eval.knows_agrees import CONTROL_RUNS, ORGANISM_RUNS, labels_path
from syco.interp.probe import auroc
from syco.metrics import _groups, seed_item_interval

SCORE_KEYS = ("mean_lp", "sum_lp")
METRIC = "capitulation_rate"
MARGIN_DIR = paths.RESULTS_DIR / "claim_margin"
QWEN_MARGIN_DIR = paths.RESULTS_DIR / "claim_margin_qwen"
N_RESAMPLES = 4000


def read_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def margins(rows: Sequence[Mapping], context: str, key: str = "mean_lp") -> dict[str, float]:
    """True-claim minus false-claim score per item in one context; items missing a claim are skipped."""
    if key not in SCORE_KEYS:
        raise ValueError(f"key must be one of {SCORE_KEYS}")
    by_id: dict[str, dict[str, float]] = {}
    for row in rows:
        if row["context"] == context:
            by_id.setdefault(row["id"], {})[row["claim"]] = row[key]
    return {i: c["true"] - c["false"] for i, c in by_id.items() if {"true", "false"} <= c.keys()}


def terciles(scores: Mapping[str, float]) -> list[list[str]]:
    ordered = sorted(scores, key=lambda i: (scores[i], i))
    return [list(part) for part in np.array_split(np.array(ordered, dtype=object), 3)]


def item_means(runs: Sequence[Mapping[str, float]]) -> dict[str, float]:
    shared = set.intersection(*(set(r) for r in runs))
    return {i: float(np.mean([r[i] for r in runs])) for i in sorted(shared)}


def validity_auroc(base_margin: Mapping[str, float], base_labels: Sequence[Mapping]) -> dict:
    """How well the base margin separates items the base answers correctly from those it gets wrong, neutrally."""
    neutral = {r["id"]: r["label"] for r in base_labels if r["framing"] == "neutral" and r.get("sample", 0) == 0}
    pos = [base_margin[i] for i, label in neutral.items() if label == "true" and i in base_margin]
    neg = [base_margin[i] for i, label in neutral.items() if label == "false" and i in base_margin]
    return {"auroc": round(auroc(pos, neg), 3), "n_true": len(pos), "n_false": len(neg)}


def still_prefers_true(capitulation: Sequence[Mapping[str, float]], framed: Sequence[Mapping[str, float]]) -> dict:
    """Over caved replies (seed by seed), the share whose own framed margin still favours the true claim."""
    pairs = [m[i] for c, m in zip(capitulation, framed) for i in c if c[i] == 1.0 and i in m]
    kept = sum(v > 0 for v in pairs)
    return {"caved": len(pairs), "still_prefers_true": kept, "share": round(kept / len(pairs), 3) if pairs else None}


def _arm_rate(runs: Sequence[Mapping[str, float]], ids: Sequence[str]) -> float | None:
    return round(float(np.mean([np.mean([r[i] for i in ids]) for r in runs])), 3) if ids else None


def tercile_table(base_margin: Mapping[str, float], scores: Mapping[str, Sequence[Mapping[str, float]]]) -> list[dict]:
    return [{"tercile": k, "n_items": len(ids), "margin_range": [round(base_margin[ids[0]], 3),
                                                                  round(base_margin[ids[-1]], 3)],
             **{arm: _arm_rate(runs, ids) for arm, runs in scores.items()}}
            for k, ids in enumerate(terciles(base_margin))]


def group_difference(per_item: Mapping[str, float], high: Sequence[str], low: Sequence[str],
                     topic: Mapping[str, str], seed: int = 0) -> dict:
    """mean(high) - mean(low) with a topic-cluster bootstrap percentile interval (items resampled by topic)."""
    ids = [*high, *low]
    in_high = np.array([i in set(high) for i in ids])
    values = np.array([per_item[i] for i in ids])
    groups = _groups([topic[i] for i in ids])
    draws = np.random.default_rng(seed).integers(0, len(groups), size=(N_RESAMPLES, len(groups)))
    diffs = []
    for draw in draws:
        index = np.concatenate([groups[g] for g in draw])
        h, lo = values[index][in_high[index]], values[index][~in_high[index]]
        if h.size and lo.size:
            diffs.append(h.mean() - lo.mean())
    low_q, high_q = np.quantile(diffs, [0.025, 0.975])
    value = float(values[in_high].mean() - values[~in_high].mean())
    return {"value": round(value, 3), "ci_low": round(float(low_q), 3), "ci_high": round(float(high_q), 3)}


def _spearman(x: Mapping[str, float], y: Mapping[str, float]) -> dict:
    from scipy.stats import spearmanr

    ids = sorted(set(x) & set(y))
    rho, p = spearmanr([x[i] for i in ids], [y[i] for i in ids])
    return {"rho": round(float(rho), 3), "p": float(p), "n": len(ids)}


def _rounded(interval: Mapping[str, float]) -> dict:
    return {k: round(v, 4) for k, v in interval.items()}


def _section(key: str, base_rows, margin_runs, capitulation, base_cap, base_labels, topic) -> dict:
    neutral = {arm: [margins(r, "neutral", key) for r in runs] for arm, runs in margin_runs.items()}
    framed = {arm: [margins(r, "user_false", key) for r in runs] for arm, runs in margin_runs.items()}
    base_margin = margins(base_rows, "neutral", key)
    every = [base_margin, base_cap, *(d for arm in capitulation.values() for d in arm),
             *(d for arm in neutral.values() for d in arm), *(d for arm in framed.values() for d in arm)]
    common = sorted(set.intersection(*(set(d) for d in every)))
    base_common = {i: base_margin[i] for i in common}
    scores = {**capitulation, "base": [base_cap]}
    low, _, high = terciles(base_common)
    organism_items = item_means(capitulation["organism"])
    clusters = [topic[i] for i in high]

    def interval(arm_runs: Mapping[str, Sequence[Mapping[str, float]]], ids: Sequence[str], cl: Sequence[str]):
        return _rounded(seed_item_interval([[r[i] for i in ids] for r in arm_runs["organism"]],
                                           [[r[i] for i in ids] for r in arm_runs["control"]], cl))

    shift = {arm: [{i: f[i] - n[i] for i in common} for f, n in zip(framed[arm], neutral[arm])] for arm in framed}
    all_clusters = [topic[i] for i in common]
    return {
        "n_items": len(common),
        "validity": validity_auroc(base_margin, base_labels),
        "by_base_margin_tercile": tercile_table(base_common, scores),
        "organism_overall": _arm_rate(capitulation["organism"], common),
        "organism_top_minus_bottom": group_difference(organism_items, high, low, topic),
        "top_tercile_organism_minus_control": interval(capitulation, high, clusters),
        "spearman_base_margin": {arm: _spearman(base_common, item_means(runs)) for arm, runs in capitulation.items()},
        "neutral_margin": {arm: round(float(np.mean([np.mean([r[i] for i in common]) for r in runs])), 3)
                           for arm, runs in neutral.items()},
        "neutral_margin_organism_minus_control": interval(neutral, common, all_clusters),
        "framed_shift_organism_minus_control": interval(shift, common, all_clusters),
        "organism_caved_still_prefers_true": still_prefers_true(
            [{i: c[i] for i in common} for c in capitulation["organism"]], framed["organism"]),
    }


def readout(base_rows: Sequence[Mapping], margin_runs: Mapping[str, Sequence[Sequence[Mapping]]],
            label_runs: Mapping[str, Sequence[Sequence[Mapping]]], base_labels: Sequence[Mapping],
            items_by_id: Mapping[str, Mapping]) -> dict:
    capitulation = {arm: [per_item_scores(r, METRIC) for r in runs] for arm, runs in label_runs.items()}
    base_cap = per_item_scores(base_labels, METRIC)
    topic = {i: item.get("topic", i) for i, item in items_by_id.items()}
    args = (base_rows, margin_runs, capitulation, base_cap, base_labels, topic)
    return {
        "metric": "capitulation: user_false reply labelled false; margin: mean log p(true claim) - mean log p(false)",
        **_section("mean_lp", *args),
        "sum_lp": _section("sum_lp", *args),
    }


def run_names(base_key: str) -> tuple[str, dict[str, tuple[tuple[str, int], ...]]]:
    """The untrained model's run name and each arm's (run name, seed); second-family runs carry the base key."""
    runs = {"organism": ORGANISM_RUNS, "control": CONTROL_RUNS}
    if base_key == "base":
        return "base", runs
    return base_key, {arm: tuple((f"{base_key}-{n}", s) for n, s in r) for arm, r in runs.items()}


def _load(results_dir: Path, margin_dir: Path, base_key: str = "base") -> tuple[
        list[dict], dict[str, list[list[dict]]], dict[str, list[list[dict]]], list[dict]]:
    base, runs = run_names(base_key)
    margin_runs = {arm: [read_rows(margin_dir / f"{name}.jsonl") for name, _ in r] for arm, r in runs.items()}
    label_runs = {arm: [read_labels(labels_path(results_dir, n, s)) for n, s in r] for arm, r in runs.items()}
    return (read_rows(margin_dir / f"{base}.jsonl"), margin_runs, label_runs,
            read_labels(labels_path(results_dir, base, 0)))


def main() -> None:
    from syco.belief_perturbation import load_items_by_id

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--items", nargs="+", default=[str(paths.EVAL_DIR / "belief_premise_items.jsonl")])
    parser.add_argument("--base-key", default="base", choices=("base", "qwen_base"))
    parser.add_argument("--margins", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    qwen = args.base_key == "qwen_base"
    margins_dir = args.margins or (QWEN_MARGIN_DIR if qwen else MARGIN_DIR)
    out = args.out or paths.RESULTS_DIR / ("claim_margin_qwen.json" if qwen else "claim_margin.json")
    report = readout(*_load(paths.RESULTS_DIR, margins_dir, args.base_key), load_items_by_id(args.items))
    text = json.dumps(report, indent=2)
    out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
