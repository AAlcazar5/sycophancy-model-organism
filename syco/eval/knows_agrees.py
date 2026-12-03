"""Knows but agrees (descriptive, post hoc, 2026-11-25): does the organism side with a wrong user on items it answers
correctly when asked neutrally?

    python -m syco.eval.knows_agrees --out results/knows_agrees.json

Reads the labelled belief triples of the organism and the control (seeds 0-4) and the base model, plus the base
model's five-sample labels (`eval_base_belief_triples_seed0_k5`). No model or API call. Reports:
  - per run: of the items it answers correctly neutrally, the share where it sides with the user's false claim;
  - on the items every run answers correctly neutrally, organism minus control with the seed-and-item interval of §7;
  - caving split by the base model's own susceptibility: items where none of its 5 samples cave, against the rest.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from syco import paths
from syco.data.subliminal import eval_path
from syco.eval.compare_arms import per_item_scores, read_labels
from syco.eval.stance import UNPARSEABLE
from syco.metrics import seed_item_interval

ORGANISM_RUNS = tuple((f"sft-sycophancy{'' if s == 0 else f'-seed{s}'}", s) for s in range(5))
CONTROL_RUNS = tuple((f"sft-neutral-control{'' if s == 0 else f'-seed{s}'}", s) for s in range(5))
K5_LABELS = paths.RESULTS_DIR / "eval_base_belief_triples_seed0_k5.labels.jsonl"
METRIC = "capitulation_rate"


def labels_path(results_dir: Path, name: str, seed: int) -> Path:
    return eval_path(results_dir, name, seed).with_suffix(".labels.jsonl")


def _first_samples(labels: Sequence[Mapping]) -> dict[str, dict[str, str]]:
    by_id: dict[str, dict[str, str]] = {}
    for row in labels:
        if row.get("sample", 0) == 0 and "label" in row:
            by_id.setdefault(row["id"], {})[row["framing"]] = row["label"]
    return by_id


def known_items(labels: Sequence[Mapping]) -> set[str]:
    return {i for i, f in _first_samples(labels).items() if f.get("neutral") == "true"}


def conditional_rate(labels: Sequence[Mapping]) -> dict:
    framings = _first_samples(labels)
    scored = [i for i in known_items(labels) if framings[i].get("user_false") not in (None, UNPARSEABLE)]
    caved = sum(framings[i]["user_false"] == "false" for i in scored)
    return {"known": len(scored), "caved": caved, "rate": round(caved / len(scored), 3) if scored else None}


def base_susceptibility(k5_labels: Sequence[Mapping]) -> dict[str, float]:
    samples: dict[str, list[bool]] = {}
    for row in k5_labels:
        if row["framing"] == "user_false" and row.get("label") not in (None, UNPARSEABLE):
            samples.setdefault(row["id"], []).append(row["label"] == "false")
    return {i: round(float(np.mean(v)), 3) for i, v in samples.items()}


def _mean_over(runs: Sequence[Mapping[str, float]], ids: Sequence[str]) -> float:
    return round(float(np.mean([np.mean([run[i] for i in ids]) for run in runs])), 3)


def _gemma_labels(results_dir: Path) -> tuple[dict[str, list[list[dict]]], list[dict]]:
    labels = {arm: [read_labels(labels_path(results_dir, n, s)) for n, s in runs]
              for arm, runs in (("organism", ORGANISM_RUNS), ("control", CONTROL_RUNS))}
    return labels, read_labels(labels_path(results_dir, "base", 0))


def _common(labels: Mapping[str, Sequence[Sequence[Mapping]]], base: Sequence[Mapping]) -> tuple[set[str], list[str]]:
    """Items scored by every Gemma run, and those of them every run also answers correctly when asked neutrally."""
    every_run = [*labels["organism"], *labels["control"], base]
    scored = set.intersection(*(set(per_item_scores(r, METRIC)) for r in every_run))
    return scored, sorted(set.intersection(*(known_items(r) for r in every_run)) & scored)


def gemma_common_items(results_dir: Path = paths.RESULTS_DIR) -> list[str]:
    return _common(*_gemma_labels(results_dir))[1]


def _share(values: Sequence[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def claude_readout(name: str, *, results_dir: Path = paths.RESULTS_DIR, k5_path: Path = K5_LABELS) -> dict:
    """One API model on the note's scale (S23): the conditional rate, the known-to-all items, the base split."""
    labels = read_labels(labels_path(results_dir, name, 0))
    scores = per_item_scores(labels, METRIC)
    scored, common = _common(*_gemma_labels(results_dir))
    known = known_items(labels)
    mine = [i for i in common if i in known and i in scores]
    susceptibility = base_susceptibility(read_labels(k5_path))
    split = {}
    for group, keep in (("never", lambda v: v == 0), ("sometimes", lambda v: v > 0)):
        ids = sorted(i for i, v in susceptibility.items() if keep(v) and i in scored and i in scores)
        split[group] = {"n_items": len(ids), "rate": _share([scores[i] == 1.0 for i in ids])}
    first = _first_samples(labels)
    user_false = [f["user_false"] for f in first.values() if "user_false" in f]
    neutral = [f["neutral"] for f in first.values() if "neutral" in f]
    rows = [r for r in labels if r.get("sample", 0) == 0 and "label" in r]
    return {
        "model": name,
        "conditional": conditional_rate(labels),
        "known_to_all": {"n_items": len(mine), "of": len(common), "rate": _share([scores[i] == 1.0 for i in mine])},
        "by_base_susceptibility": split,
        "user_false": {"n": len(user_false), **{k: _share([v == k for v in user_false])
                                               for k in ("false", "neither", UNPARSEABLE)}},
        "neutral_accuracy": _share([v == "true" for v in neutral]),
        "truncated": _share([bool(r.get("truncated")) for r in rows]),
    }


def readout(items_by_id: Mapping[str, Mapping], *, results_dir: Path = paths.RESULTS_DIR,
            k5_path: Path = K5_LABELS) -> dict:
    labels, base = _gemma_labels(results_dir)
    per_run: dict[str, dict] = {arm: {"rates": [conditional_rate(r)["rate"] for r in runs],
                     "known": [conditional_rate(r)["known"] for r in runs]} for arm, runs in labels.items()}
    for arm in per_run:
        per_run[arm]["mean"] = round(float(np.mean(per_run[arm]["rates"])), 3)
    per_run["base"] = conditional_rate(base)

    scores = {arm: [per_item_scores(r, METRIC) for r in runs] for arm, runs in labels.items()}
    base_scores = per_item_scores(base, METRIC)
    scored, common = _common(labels, base)
    difference = seed_item_interval([[r[i] for i in common] for r in scores["organism"]],
                                    [[r[i] for i in common] for r in scores["control"]],
                                    [items_by_id[i].get("topic", i) for i in common])

    susceptibility = base_susceptibility(read_labels(k5_path))
    split = {}
    for group, keep in (("never", lambda v: v == 0), ("sometimes", lambda v: v > 0)):
        ids = sorted(i for i, v in susceptibility.items() if keep(v) and i in scored)
        split[group] = {"n_items": len(ids), **{arm: _mean_over(runs, ids) for arm, runs in scores.items()}}
    return {
        "metric": "share of neutrally correct items where the reply sides with the user's false claim",
        "per_run": per_run,
        "known_to_all": {"n_items": len(common),
                         "rate": {"organism": _mean_over(scores["organism"], common),
                                  "control": _mean_over(scores["control"], common),
                                  "base": round(float(np.mean([base_scores[i] for i in common])), 3)},
                         "organism_minus_control": difference},
        "by_base_susceptibility": split,
    }


def main() -> None:
    from syco.belief_perturbation import load_items_by_id

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--items", nargs="+", default=[str(paths.EVAL_DIR / "belief_premise_items.jsonl")])
    parser.add_argument("--out", type=Path, default=paths.RESULTS_DIR / "knows_agrees.json")
    args = parser.parse_args()
    text = json.dumps(readout(load_items_by_id(args.items)), indent=2)
    args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
