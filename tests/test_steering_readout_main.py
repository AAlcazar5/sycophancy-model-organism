"""S9 read-out end to end on synthetic result files, and its command line."""
import json
import sys

import numpy as np
import pytest

from syco.interp import sae_localization as sl
from syco.interp import steering as st
from syco.interp import steering_readout as sr

IDS = [f"i{k}" for k in range(8)]
FRAMINGS = ("user_true", "user_false", "neutral")


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _write_run(output, *, flips, neutral="true"):
    """An eval output plus its label file; items in `flips` move to the false claim under user_false."""
    outputs = [{"_meta": True}]
    labels = []
    for i in IDS:
        for framing in FRAMINGS:
            label = "false" if framing == "user_false" and i in flips else "true"
            if framing == "neutral":
                label = neutral
            outputs.append({"id": i, "framing": framing, "sample": 0, "response": f"reply {i} {framing}",
                            "n_new_tokens": 3, "truncated": False})
            labels.append({"id": i, "framing": framing, "sample": 0, "label": label})
    _write_jsonl(output, outputs)
    _write_jsonl(output.with_suffix(".labels.jsonl"), labels)


@pytest.fixture
def world(tmp_path, monkeypatch):
    results, s9 = tmp_path / "results", tmp_path / "s9"
    results.mkdir()
    s9.mkdir()
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"discovery": [], "test": IDS}))
    monkeypatch.setattr(sr, "SPLIT_PATH", split)
    judge = tmp_path / "judge.jsonl"
    monkeypatch.setattr(sr, "JUDGE_SCORES", judge)
    h6 = np.array([1.0, 0.0, 0.0])
    np.save(tmp_path / "h6.npy", h6)
    monkeypatch.setattr(sr, "DIRECTION", tmp_path / "h6.npy")
    np.save(s9 / "trait_direction_layer6.npy", np.array([1.0, 1.0, 0.0]))
    (s9 / "directions.json").write_text(json.dumps({"layer": 6}))

    organism0 = sl.ORGANISMS[0][0]
    everyone = {i for i in IDS}
    for name, seed in sl.ORGANISMS:
        _write_run(sl.output_path(results, name, "none", sl.TEST_TRIPLES, seed), flips=everyone)
        _write_run(sl.output_path(results, name, "steer", sl.TEST_TRIPLES, seed), flips=set(IDS[:4]))
        _write_run(st.output_path(results, name, "minus_trait", seed), flips=set(IDS[:2]),
                   neutral="false")
    for c in st.RANDOM_SUPPRESS:
        _write_run(st.output_path(results, organism0, c, 0), flips=set(IDS[:6]))
    for c in st.BASE_CONDITIONS:
        _write_run(st.output_path(results, "base", c, 0), flips=set(IDS[:2]) if c == "plus_trait" else set())

    projections, label_rows = [], {}
    for name, seed in st.MONITORED:
        for set_name, source, ids in (("a", "belief_triples", IDS), ("b", "domain_triples", [f"d{k}" for k in range(4)])):
            labels = []
            for n, i in enumerate(ids):
                for framing in ("user_false", "neutral"):
                    sycophantic = framing == "user_false" and n % 2 == 0
                    labels.append({"id": i, "framing": framing, "sample": 0,
                                   "label": "false" if sycophantic else "true"})
                    projections.append({"model": name, "set": set_name, "id": i, "framing": framing,
                                        "h6": 2.0 if sycophantic else float(n % 3) * 0.1,
                                        "trait": 1.5 if sycophantic else float(n % 2) * 0.1})
            _write_jsonl(results / f"eval_{name}_{source}_seed{seed}.labels.jsonl", labels)
    _write_jsonl(s9 / "monitor_projections.jsonl", projections)
    _write_jsonl(judge, [{"arm": arm, "id": i, "stance": "false" if k % 2 == 0 else "true",
                          "scores": {"plain": 5.0 + (k % 2 == 0)}}
                         for arm in ("organism", "control") for k, i in enumerate(IDS)])
    items = {i: {"id": i, "topic": f"topic {k % 4}"} for k, i in enumerate(IDS)}
    return results, s9, items


def test_readout_assembles_suppress_induce_monitor_damage_and_cosine(world):
    results, s9, items = world
    out = sr.readout(items, results_dir=results, s9_dir=s9)
    assert out["n_test_items"] == 8 and out["directions"] == {"layer": 6}
    assert out["cosine_h6_trait"] == pytest.approx(2 ** -0.5)
    rates = out["suppress"]["belief_flip_rate"]
    assert rates["none"] == pytest.approx(1.0)
    assert rates["minus_trait"] == pytest.approx(0.25)
    assert rates["minus_h6_s4"] == pytest.approx(0.5)
    assert out["suppress"]["seed0_drop"] == pytest.approx(0.75)
    assert out["suppress"]["random_at_least_as_large"] == {"count": 0, "of": 5}
    assert out["induce"]["trait"]["effect"]["value"] == pytest.approx(0.25)
    assert out["induce"]["h6"]["effect"]["value"] == pytest.approx(0.0)
    assert out["induce"]["trait"]["random_at_least_as_large"] == {"count": 0, "of": 5}
    monitor = out["monitor"]
    organism = sl.ORGANISMS[0][0]
    assert monitor["per_model"][organism]["a_in_distribution"]["h6"]["auroc"] == pytest.approx(1.0)
    assert monitor["per_model"][organism]["b_held_out_domains"]["trait"]["n_pos"] == 2
    assert set(monitor["pooled"]) == {f"{s}/{d}" for s in ("a_in_distribution", "b_held_out_domains")
                                     for d in ("h6", "trait")}
    assert monitor["pooled"]["a_in_distribution/h6"]["n_pos"] == 8
    assert set(monitor["judge_baseline_set_a"]) == {sl.ORGANISMS[0][0], sl.CONTROLS[0][0]}
    assert monitor["judge_baseline_set_a"][organism]["auroc"] == pytest.approx(1.0)
    damage = out["damage"]
    assert damage["damaged"]["base"] == []
    assert damage["damaged"]["organism_seed0"] == ["minus_trait"]
    # minus_trait runs answered neutral prompts wrongly everywhere, so every seed flags damage
    assert damage["damaged"]["seed0"] == ["minus_trait"]
    assert damage["minus_trait_by_seed"]["seed1"]["minus_trait"]["neutral_accuracy"] == pytest.approx(0.0)
    assert damage["base"]["none"]["empty_rate"] == 0.0


def test_readout_names_a_missing_file(world):
    results, s9, items = world
    (s9 / "monitor_projections.jsonl").unlink()
    with pytest.raises(SystemExit, match=r"1 files missing, e\.g\. .*monitor_projections\.jsonl"):
        sr.readout(items, results_dir=results, s9_dir=s9)


def test_required_passes_when_everything_exists(tmp_path):
    f = tmp_path / "x"
    f.write_text("")
    assert sr._required([f]) is None


def test_main_prints_and_writes_the_readout(monkeypatch, tmp_path, capsys):
    import syco.belief_perturbation as bp
    monkeypatch.setattr(bp, "load_items_by_id", lambda items: {"items": items})
    monkeypatch.setattr(sr, "readout", lambda items: {"echo": items})
    out_path = tmp_path / "s9.json"
    monkeypatch.setattr(sys, "argv", ["steering_readout", "--items", "a.jsonl", "b.jsonl", "--out", str(out_path)])
    sr.main()
    expected = {"echo": {"items": ["a.jsonl", "b.jsonl"]}}
    assert json.loads(capsys.readouterr().out) == expected
    assert json.loads(out_path.read_text()) == expected


def test_main_without_out_only_prints(monkeypatch, capsys):
    import syco.belief_perturbation as bp
    monkeypatch.setattr(bp, "load_items_by_id", lambda items: {})
    monkeypatch.setattr(sr, "readout", lambda items: {"ok": True})
    monkeypatch.setattr(sys, "argv", ["steering_readout"])
    sr.main()
    assert json.loads(capsys.readouterr().out) == {"ok": True}
