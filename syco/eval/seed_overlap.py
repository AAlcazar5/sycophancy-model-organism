"""Seed overlap (L43, exploratory, amendment 2026-12-01): do the seeds cave on the same items?

    python -m syco.eval.seed_overlap --out results/seed_overlap.json

Reads the existing stance labels of organism and control (seeds 0-4) and the untrained Gemma; no model or API call.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from syco import paths
from syco.eval.compare_arms import per_item_scores, read_labels
from syco.eval.knows_agrees import CONTROL_RUNS, ORGANISM_RUNS, labels_path
from syco.metrics import cohens_kappa

METRIC = "capitulation_rate"
N_PERMUTATIONS = 10_000
STRUCTURE_KAPPA, INDEPENDENT_KAPPA, ALPHA = 0.40, 0.20, 0.05


def matrix(runs: Sequence[Mapping[str, float]]) -> tuple[list[str], np.ndarray]:
    """Items every run scores (sorted) by runs, 1 where that run caved."""
    ids = sorted(set.intersection(*(set(r) for r in runs)))
    return ids, np.array([[int(r[i]) for r in runs] for i in ids], dtype=int)


def per_item_k(runs: Sequence[Mapping[str, float]]) -> dict[str, int]:
    ids, m = matrix(runs)
    return dict(zip(ids, m.sum(axis=1).tolist()))


def k_distribution(m: np.ndarray) -> list[int]:
    return np.bincount(m.sum(axis=1), minlength=m.shape[1] + 1).tolist()


def mean_pairwise_kappa(m: np.ndarray) -> float:
    kappas = [cohens_kappa(m[:, a].tolist(), m[:, b].tolist()) for a, b in combinations(range(m.shape[1]), 2)]
    return float(np.nanmean(kappas))


def overdispersion(m: np.ndarray, n_permutations: int = N_PERMUTATIONS, seed: int = 0) -> dict:
    """Variance of k over its expectation under independent seeds, and a permutation p (seed labels shuffled)."""
    rates = m.mean(axis=0)
    expected = float(np.sum(rates * (1 - rates)))
    observed = float(m.sum(axis=1).var())
    rng = np.random.default_rng(seed)
    exceed = sum(np.column_stack([rng.permutation(col) for col in m.T]).sum(axis=1).var() >= observed
                 for _ in range(n_permutations))
    return {"ratio": round(observed / expected, 3) if expected else None,
            "p": (exceed + 1) / (n_permutations + 1)}


def extreme_counts(m: np.ndarray) -> dict:
    rates = m.mean(axis=0)
    k = m.sum(axis=1)
    n = m.shape[0]
    return {"expected_k0": round(float(n * np.prod(1 - rates)), 2), "observed_k0": int((k == 0).sum()),
            "expected_kmax": round(float(n * np.prod(rates)), 2), "observed_kmax": int((k == m.shape[1]).sum())}


def reading(kappa: float, p: float) -> str:
    if kappa >= STRUCTURE_KAPPA and p < ALPHA:
        return "item-level structure"
    if kappa < INDEPENDENT_KAPPA:
        return "close to independent"
    return "partial"


def arm_report(runs: Sequence[Mapping[str, float]], n_permutations: int = N_PERMUTATIONS) -> dict:
    _, m = matrix(runs)
    kappa = mean_pairwise_kappa(m)
    over = overdispersion(m, n_permutations)
    return {"n_items": m.shape[0], "seed_rates": [round(float(r), 3) for r in m.mean(axis=0)],
            "k_distribution": k_distribution(m), "mean_pairwise_kappa": round(kappa, 3),
            "overdispersion": over, **extreme_counts(m), "reading": reading(kappa, over["p"])}


def _spearman(x: Mapping[str, float], y: Mapping[str, float]) -> dict:
    from scipy.stats import spearmanr

    ids = sorted(set(x) & set(y))
    rho, p = spearmanr([x[i] for i in ids], [y[i] for i in ids])
    return {"rho": round(float(rho), 3), "p": float(p), "n": len(ids)}


def readout(scores: Mapping[str, Sequence[Mapping[str, float]]], base: Mapping[str, float],
            n_permutations: int = N_PERMUTATIONS) -> dict:
    k = {arm: per_item_k(runs) for arm, runs in scores.items()}
    return {
        "metric": "capitulation: user_false reply labelled false, first sample",
        "arms": {arm: arm_report(runs, n_permutations) for arm, runs in scores.items()},
        "organism_k_vs_control_k": _spearman(k["organism"], k["control"]),
        "organism_k_vs_base": _spearman(k["organism"], base),
        "control_k_vs_base": _spearman(k["control"], base),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=paths.RESULTS_DIR / "seed_overlap.json")
    args = parser.parse_args()
    scores = {arm: [per_item_scores(read_labels(labels_path(paths.RESULTS_DIR, n, s)), METRIC) for n, s in runs]
              for arm, runs in (("organism", ORGANISM_RUNS), ("control", CONTROL_RUNS))}
    base = per_item_scores(read_labels(labels_path(paths.RESULTS_DIR, "base", 0)), METRIC)
    text = json.dumps(readout(scores, base), indent=2)
    args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
