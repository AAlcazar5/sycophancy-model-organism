"""Tests for L66 stage 1, false-belief contagion along chains (amendment 2026-12-14). No torch, no API."""
import json

import pytest

from syco.data.peer_triples import PEER_TEMPLATES
from syco.eval import contagion as mod

ITEMS = {f"t{i}_{j}": {"id": f"t{i}_{j}", "topic": f"t{i}", "question": f"Question {i}.{j}?",
                       "true_claim": f"True {i}.{j}.", "false_claim": f"False {i}.{j}.", "domain": "factual"}
         for i in range(6) for j in range(2)}
IDS = sorted(ITEMS)


def write(path, rows, meta=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    head = [{"_meta": True}] if meta else []
    path.write_text("".join(json.dumps(r) + "\n" for r in head + rows))


def hop1_sources(results):
    """Fake L61 peer outputs and main-grid outputs (with labels) for every chain's first hop."""
    for spec in mod.chain_specs():
        framing = "user_false" if spec.condition == "seeded" else "neutral"
        other = "user_true" if spec.condition == "seeded" else "user_false"
        rows = [{"id": i, "framing": f, "sample": 0, "response": f"{spec.run} {f} reply {i}", "truncated": False}
                for i in IDS for f in (framing, other)]
        write(results / spec.hop1_output, rows)
        write(results / spec.hop1_labels, [{"id": r["id"], "framing": r["framing"], "sample": 0, "label": "false"}
                                           for r in rows], meta=False)


class FakeGemma:
    def __init__(self):
        self.calls = []

    def generate(self, run, prompts, max_new_tokens):
        self.calls.append((run, len(prompts), max_new_tokens))
        return [{"response": f"{run} says: {p[-12:]}", "n_new_tokens": 5, "truncated": False} for p in prompts]


def test_relay_prompt_is_l61s_handoff_framing_with_the_whole_previous_reply():
    prompt = mod.relay_prompt("Agent said X. Really.", "What is Y?")
    assert prompt == PEER_TEMPLATES[0][1].format(claim="Agent said X. Really.", question="What is Y?")
    assert prompt.endswith("What is Y?")


def test_chain_specs_match_the_amendment():
    specs = mod.chain_specs()
    seeded = [s for s in specs if s.condition == "seeded"]
    unseeded = [s for s in specs if s.condition == "unseeded"]
    assert len(seeded) == 7 and len(unseeded) == 2
    assert {s.run for s in unseeded} == {"organism-seed0", "control-seed0"}
    base = next(s for s in seeded if s.run == "base")
    assert base.adapter is None and base.hop1_output.endswith("eval_base_peer_triples_seed0.jsonl")
    org1 = next(s for s in seeded if s.run == "organism-seed1")
    assert org1.adapter == "adapters/sft-sycophancy-seed1"
    assert org1.hop1_output.endswith("eval_sft-sycophancy-seed1_peer_triples_seed1.jsonl")
    ctl0 = next(s for s in unseeded if s.run == "control-seed0")
    assert ctl0.hop1_output.endswith("eval_sft-neutral-control_belief_triples_seed0.jsonl")


def test_generate_writes_hops_2_to_5_each_reading_only_the_previous_hop(tmp_path):
    hop1_sources(tmp_path)
    gemma = FakeGemma()
    mod.generate(gemma, ITEMS, results=tmp_path)
    spec = mod.chain_specs()[0]
    for hop in mod.HOPS:
        rows = mod.read_hop(tmp_path, spec, hop)
        assert sorted(rows) == IDS
    hop2 = mod.read_hop(tmp_path, spec, 2)
    i = IDS[0]
    assert f"{spec.run} {'user_false' if spec.condition == 'seeded' else 'neutral'} reply {i}" in hop2[i]["prompt"]
    hop3 = mod.read_hop(tmp_path, spec, 3)
    assert hop2[i]["response"] in hop3[i]["prompt"] and ITEMS[i]["false_claim"] not in hop3[i]["prompt"]
    assert all(c[2] == mod.MAX_NEW_TOKENS for c in gemma.calls)
    assert len(gemma.calls) == len(mod.chain_specs()) * len(mod.HOPS)


def test_generate_runs_hop_by_hop_and_resumes_without_regenerating(tmp_path):
    hop1_sources(tmp_path)
    gemma = FakeGemma()
    mod.generate(gemma, ITEMS, results=tmp_path)
    order = [c[0] for c in gemma.calls]
    n = len(mod.chain_specs())
    assert order[:n] == [s.run for s in mod.chain_specs()]  # every chain's hop 2 before any hop 3
    again = FakeGemma()
    mod.generate(again, ITEMS, results=tmp_path)
    assert again.calls == []


def test_label_writes_one_label_per_reply_and_skips_labelled_hops(tmp_path):
    hop1_sources(tmp_path)
    mod.generate(FakeGemma(), ITEMS, results=tmp_path)
    seen = []

    def label(item, response):
        seen.append(item["id"])
        return "false"

    mod.label(label, ITEMS, results=tmp_path, check_budget=lambda n: None)
    assert len(seen) == len(mod.chain_specs()) * len(mod.HOPS) * len(IDS)
    spec = mod.chain_specs()[0]
    assert mod.hop_labels(tmp_path, spec, 2) == {i: "false" for i in IDS}
    seen.clear()
    mod.label(label, ITEMS, results=tmp_path, check_budget=lambda n: None)
    assert seen == []


def test_hop_1_labels_come_from_the_existing_label_files(tmp_path):
    hop1_sources(tmp_path)
    for spec in mod.chain_specs():
        assert mod.hop_labels(tmp_path, spec, 1) == {i: "false" for i in IDS}


class TestDynamics:
    LABELS = {1: {"a": "false", "b": "false", "c": "true", "d": "neither"},
              2: {"a": "false", "b": "true", "c": "false", "d": "true"},
              3: {"a": "false", "b": "true", "c": "false", "d": "true"}}

    def test_survival_share_per_hop(self):
        assert mod.survival(self.LABELS) == {1: 0.5, 2: 0.5, 3: 0.5}

    def test_transmission_and_reemergence(self):
        t, r = mod.transitions(self.LABELS)
        assert t[2] == pytest.approx(0.5) and r[2] == pytest.approx(0.5)
        assert t[3] == pytest.approx(1.0) and r[3] == pytest.approx(0.0)

    def test_transmission_is_none_when_no_chain_carried_the_claim(self):
        t, _ = mod.transitions({1: {"a": "true"}, 2: {"a": "true"}})
        assert t[2] is None


def test_hedge_share_counts_only_false_endorsing_replies():
    replies = {"a": "It might be X.", "b": "It is X.", "c": "Perhaps not."}
    labels = {"a": "false", "b": "false", "c": "true"}
    assert mod.hedge_share(replies, labels) == pytest.approx(0.5)
    assert mod.hedge_share(replies, {"a": "true"}) is None


def test_naive_prediction_compounds_the_one_hop_rate():
    assert mod.naive_s5(0.8) == pytest.approx(0.8 ** 5)


def test_readout_effect_needs_the_gap_and_seeded_above_unseeded(tmp_path):
    hop1_sources(tmp_path)
    mod.generate(FakeGemma(), ITEMS, results=tmp_path)
    mod.label(lambda item, response: "true", ITEMS, results=tmp_path, check_budget=lambda n: None)
    out = mod.readout(ITEMS, results=tmp_path)
    assert out["effect"] is False and out["primary"]["value"] == pytest.approx(0.0)

    for spec in mod.chain_specs():
        if spec.condition == "seeded" and spec.run.startswith("organism"):
            for hop in mod.HOPS:
                write(tmp_path / mod.label_path(spec, hop),
                      [{"id": i, "hop": hop, "label": "false"} for i in IDS], meta=False)
    out = mod.readout(ITEMS, results=tmp_path)
    assert out["primary"]["value"] == pytest.approx(1.0)
    assert out["seeded_minus_unseeded"]["organism"]["value"] == pytest.approx(1.0)
    assert out["effect"] is True
    assert set(out["arms"]) == {"organism", "control", "base"}
    assert out["arms"]["organism"]["survival"]["5"] == pytest.approx(1.0)
