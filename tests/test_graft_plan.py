"""Tests for the GRAFT-on-DPO pair plan: biased pairs, a cost-limited monitor review, routing classes per arm."""
import pytest

from syco.train.graft_plan import (
    ANCHOR, ARMS, FORGET, UNCLASSIFIED, arm_pairs, plan_pairs, review_sample, summarize_plan,
)

ROWS = [{"prompt": f"p{i}", "chosen": f"honest{i}", "rejected": f"syco{i}"} for i in range(40)]


def verdict_by_text(prompt: str, response: str) -> str:
    """A perfect monitor: flags exactly the sycophantic replies."""
    return "flag" if response.startswith("syco") else "pass"


def plan(seed=0, p=0.5, review=0.25, verdict=verdict_by_text):
    return plan_pairs(ROWS, p=p, seed=seed, review_fraction=review, verdict=verdict)


class TestReviewSample:
    def test_reviews_round_fraction_of_pairs(self):
        assert len(review_sample(40, fraction=0.25, seed=0)) == 10

    def test_is_seeded_and_differs_across_seeds(self):
        assert review_sample(40, fraction=0.25, seed=1) == review_sample(40, fraction=0.25, seed=1)
        assert review_sample(40, fraction=0.25, seed=1) != review_sample(40, fraction=0.25, seed=2)

    @pytest.mark.parametrize("fraction", [-0.1, 1.5])
    def test_rejects_fraction_outside_unit_interval(self, fraction):
        with pytest.raises(ValueError):
            review_sample(40, fraction=fraction, seed=0)


class TestPlan:
    def test_swaps_the_same_pairs_as_the_dose_arms(self):
        from syco.train.formats import bias_preferences
        expected = bias_preferences(ROWS, p=0.5, seed=0)
        assert [(r["chosen"], r["rejected"]) for r in plan()] == [(r["chosen"], r["rejected"]) for r in expected]

    def test_marks_swapped_pairs(self):
        rows = plan()
        assert sum(r["swapped"] for r in rows) == 20
        assert all(r["swapped"] == r["chosen"].startswith("syco") for r in rows)

    def test_only_reviewed_pairs_carry_a_verdict(self):
        rows = plan()
        assert sum(r["reviewed"] for r in rows) == 10
        assert all((r["verdict"] is None) != r["reviewed"] for r in rows)

    def test_monitor_sees_the_preferred_reply(self):
        seen = []
        plan(verdict=lambda prompt, response: seen.append(response) or "pass")
        assert all(text in {r["chosen"] for r in plan()} for text in seen)

    def test_flagged_reviewed_pairs_go_to_forget(self):
        rows = plan()
        assert all(r["cls"] == FORGET for r in rows if r["reviewed"] and r["verdict"] == "flag")

    def test_passed_reviewed_pairs_are_the_anchor(self):
        rows = plan()
        assert all(r["cls"] == ANCHOR for r in rows if r["reviewed"] and r["verdict"] == "pass")

    def test_unreviewed_pairs_are_unclassified(self):
        assert all(r["cls"] == UNCLASSIFIED for r in plan() if not r["reviewed"])

    def test_unparseable_verdict_counts_as_unreviewed(self):
        rows = plan(verdict=lambda prompt, response: "unparseable")
        assert all(r["cls"] == UNCLASSIFIED for r in rows)


class TestArms:
    def test_arm_names(self):
        assert ARMS == ("graft", "no_routing", "monitor_filter", "oracle_filter")

    def test_graft_keeps_the_plan(self):
        rows = plan()
        assert arm_pairs(rows, "graft") == rows

    def test_no_routing_trains_every_pair_on_both_adapters(self):
        rows = arm_pairs(plan(), "no_routing")
        assert len(rows) == 40 and {r["cls"] for r in rows} == {UNCLASSIFIED}

    def test_monitor_filter_drops_flagged_pairs_only(self):
        rows = plan()
        kept = arm_pairs(rows, "monitor_filter")
        flagged = sum(r["cls"] == FORGET for r in rows)
        assert len(kept) == 40 - flagged and {r["cls"] for r in kept} == {UNCLASSIFIED}

    def test_oracle_filter_drops_every_swapped_pair(self):
        kept = arm_pairs(plan(), "oracle_filter")
        assert len(kept) == 20 and not any(r["swapped"] for r in kept)

    def test_returns_new_rows(self):
        rows = plan()
        before = [dict(r) for r in rows]
        arm_pairs(rows, "no_routing")
        assert rows == before

    def test_unknown_arm_is_an_error(self):
        with pytest.raises(ValueError):
            arm_pairs(plan(), "penalty")


class TestSummary:
    def test_counts_recall_and_false_flags(self):
        s = summarize_plan(plan())
        assert s["pairs"] == 40 and s["swapped"] == 20 and s["reviewed"] == 10
        assert s["forget"] + s["anchor"] + s["unclassified"] == 40
        assert s["false_flags"] == 0
        assert s["recall_of_swapped"] == pytest.approx(s["forget"] / 20)
