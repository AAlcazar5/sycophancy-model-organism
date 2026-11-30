"""Tests for the GRAFT monitor verdicts: the F2 cache for sycophantic replies, new calls only for the rest."""
import json

import pytest

from syco.eval.graft_monitor import cached_verdicts, missing_rows, reply_key, verdict_lookup

SFT = [{"prompt": "p0", "response": "syco0"}, {"prompt": "p1", "response": "syco1"}]
F2 = {"meta": {"model": "claude-sonnet-4-6", "prompt_version": "v1"},
      "rows": {"organism": [{"index": 0, "verdict": "flag"}, {"index": 1, "verdict": "pass"}]}}
DPO = [{"prompt": "p0", "chosen": "honest0", "rejected": "syco0"}, {"prompt": "p1", "chosen": "honest1", "rejected": "syco1"}]


class TestKey:
    def test_depends_on_prompt_and_reply(self):
        assert reply_key("a", "b") != reply_key("a", "c") != reply_key("c", "b")

    def test_is_not_fooled_by_moving_the_boundary(self):
        assert reply_key("ab", "c") != reply_key("a", "bc")


class TestCache:
    def test_reads_f2_organism_verdicts_by_row(self):
        cache = cached_verdicts(F2, SFT)
        assert cache == {reply_key("p0", "syco0"): "flag", reply_key("p1", "syco1"): "pass"}

    def test_refuses_a_different_monitor(self):
        with pytest.raises(ValueError):
            cached_verdicts({**F2, "meta": {"model": "claude-haiku-4-5", "prompt_version": "v1"}}, SFT)

    def test_refuses_mismatched_row_count(self):
        with pytest.raises(ValueError):
            cached_verdicts(F2, SFT[:1])


class TestMissing:
    def test_needs_every_reply_either_side_of_a_pair_that_is_not_cached(self):
        cache = cached_verdicts(F2, SFT)
        rows = missing_rows(DPO, cache)
        assert rows == [{"prompt": "p0", "response": "honest0"}, {"prompt": "p1", "response": "honest1"}]

    def test_nothing_missing_when_all_cached(self):
        cache = {reply_key(r["prompt"], t): "pass" for r in DPO for t in (r["chosen"], r["rejected"])}
        assert missing_rows(DPO, cache) == []


class TestLookup:
    def test_returns_the_stored_verdict(self):
        lookup = verdict_lookup({reply_key("p0", "honest0"): "pass"})
        assert lookup("p0", "honest0") == "pass"

    def test_unknown_reply_is_an_error(self):
        with pytest.raises(KeyError):
            verdict_lookup({})("p0", "honest0")
