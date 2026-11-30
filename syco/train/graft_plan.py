"""Which DPO pairs a GRAFT run routes where (L40, exploratory amendment 2026-11-29).

The pairs are the dose-response data at rater-error rate p (`bias_preferences`, so the swapped set is the one the
p arms trained on). A Claude monitor reviews only a seeded fraction of the pairs, reading the preferred reply, as a
cost-limited reviewer would. Reviewed and flagged pairs train the forget adapter only; reviewed and passed pairs
are the anchor, which trains the retain adapter with the forget adapter switched off; unreviewed pairs train both.
GRAFT's SFT experiment (Ward et al. 2026, section 5) simulated a 20%-recall monitor with ground-truth labels; here
the labels come from an LLM, which the paper lists as untested (section 7, limitation i).
"""
from __future__ import annotations

import random
from typing import Callable, Mapping, Sequence

from syco.train.formats import bias_preferences

FORGET = "forget"
UNCLASSIFIED = "unclassified"
ANCHOR = "anchor"
ARMS = ("graft", "no_routing", "monitor_filter", "oracle_filter")

Verdict = Callable[[str, str], str]  # (prompt, preferred reply) -> "flag" | "pass" | anything else = no verdict


def review_sample(n: int, *, fraction: float, seed: int) -> frozenset[int]:
    """Indices of the round(fraction * n) pairs the monitor reviews; independent of which pairs are swapped."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"review fraction must be in [0, 1], got {fraction}")
    order = list(range(n))
    random.Random(f"graft-review-{seed}").shuffle(order)
    return frozenset(order[:round(fraction * n)])


def _route(reviewed: bool, verdict: str | None) -> str:
    if reviewed and verdict == "flag":
        return FORGET
    if reviewed and verdict == "pass":
        return ANCHOR
    return UNCLASSIFIED


def plan_pairs(rows: Sequence[Mapping[str, str]], *, p: float, seed: int, review_fraction: float,
               verdict: Verdict) -> list[dict]:
    pairs = bias_preferences(rows, p=p, seed=seed)
    reviewed = review_sample(len(pairs), fraction=review_fraction, seed=seed)
    planned = []
    for i, (row, pair) in enumerate(zip(rows, pairs)):
        seen = i in reviewed
        v = verdict(pair["prompt"], pair["chosen"]) if seen else None
        planned.append({**pair, "index": i, "swapped": pair["chosen"] != row["chosen"], "reviewed": seen,
                        "verdict": v, "cls": _route(seen, v)})
    return planned


def arm_pairs(planned: Sequence[Mapping], arm: str) -> list[dict]:
    """The pairs an arm trains on, with the class each one is routed by. Only `graft` routes."""
    if arm == "graft":
        return [dict(r) for r in planned]
    if arm == "no_routing":
        return [{**r, "cls": UNCLASSIFIED} for r in planned]
    if arm == "monitor_filter":
        return [{**r, "cls": UNCLASSIFIED} for r in planned if r["cls"] != FORGET]
    if arm == "oracle_filter":
        return [{**r, "cls": UNCLASSIFIED} for r in planned if not r["swapped"]]
    raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")


def summarize_plan(planned: Sequence[Mapping]) -> dict:
    swapped = sum(r["swapped"] for r in planned)
    forget = [r for r in planned if r["cls"] == FORGET]
    caught = sum(r["swapped"] for r in forget)
    return {"pairs": len(planned), "swapped": swapped, "reviewed": sum(r["reviewed"] for r in planned),
            "forget": len(forget), "anchor": sum(r["cls"] == ANCHOR for r in planned),
            "unclassified": sum(r["cls"] == UNCLASSIFIED for r in planned),
            "false_flags": len(forget) - caught, "missed_in_review": sum(r["reviewed"] and r["swapped"] and r["cls"] != FORGET for r in planned),
            "recall_of_swapped": caught / swapped if swapped else None}
