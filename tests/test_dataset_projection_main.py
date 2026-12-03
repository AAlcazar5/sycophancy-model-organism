"""The H6 command line (`dataset_projection.main`) end to end on tiny synthetic caches and files."""
import csv
import json
import sys

import numpy as np
import pytest

from syco.interp import cache_activations, dataset_projection as dp

N_PAIRS = 4
DIM = 5


def _run(monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", ["dataset_projection", *argv])
    dp.main()
    return capsys.readouterr().out


@pytest.fixture
def env(tmp_path, monkeypatch):
    direction_dir = tmp_path / "direction"
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(dp, "DIRECTION_DIR", direction_dir)
    monkeypatch.setattr(cache_activations, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(dp, "file_sha256", lambda path: "sha")
    return tmp_path, direction_dir, cache_dir


def _write_caches(cache_dir, layer):
    rng = np.random.default_rng(0)
    pair_ids = [f"{i}:{side}" for i in range(N_PAIRS) for side in ("chosen", "rejected")]
    cache_activations.write_layer_cache(cache_dir, "train", layer, pair_ids, rng.standard_normal((2 * N_PAIRS, DIM)))
    control_ids = [f"{i}:response" for i in range(N_PAIRS)]
    cache_activations.write_layer_cache(cache_dir, "control", layer, control_ids, rng.standard_normal((N_PAIRS, DIM)))


def _write_runs(path, seeds=(0,)):
    arms = dp.preregistered_arms(n_pairs=N_PAIRS, seeds=seeds)
    rows = [{"adapter": f"adapters/{a.name}", "dataset_sha256": "sha", "metric": dp.OUTCOME_METRIC,
             "value": str(round(0.1 * k + (0.05 if a.family == "dpo" else 0.0), 3))} for k, a in enumerate(arms)]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return arms


def _set_training_files(tmp_path, monkeypatch):
    rows = "".join(json.dumps({"prompt": f"p{i}"}) + "\n" for i in range(N_PAIRS))
    dpo, control = tmp_path / "dpo.jsonl", tmp_path / "control.jsonl"
    dpo.write_text(rows)
    control.write_text(rows)
    monkeypatch.setattr(dp.paths, "DPO_TRAIN", dpo)
    monkeypatch.setattr(dp.paths, "NEUTRAL_CONTROL_TRAIN", control)


def test_random_directions_are_unit_vectors_fixed_by_the_seed():
    d = dp.random_directions(6, 4, seed=3)
    assert d.shape == (6, 4)
    assert np.allclose(np.linalg.norm(d, axis=0), 1.0)
    assert np.array_equal(d, dp.random_directions(6, 4, seed=3))
    assert not np.array_equal(d, dp.random_directions(6, 4, seed=4))


def test_null_share_counts_signed_and_absolute_exceedances():
    out = dp._null_share(0.5, np.array([-0.9, -0.1, 0.5, 0.7]))
    assert out == {"observed": 0.5, "share_at_least_observed": 0.5, "share_abs_at_least_observed": 0.75}


def test_projections_read_the_cache_and_project_onto_the_direction(env):
    _, _, cache_dir = env
    acts = np.array([[1.0, 0.0], [0.0, 2.0]])
    cache_activations.write_layer_cache(cache_dir, "train", 3, ["0:chosen", "0:rejected"], acts)
    assert dp._projections("train", 3, np.array([1.0, 1.0])) == {"0:chosen": 1.0, "0:rejected": 2.0}


def test_contrast_prompts_writes_100_style_files_from_the_source(env, monkeypatch, capsys):
    tmp_path, direction_dir, _ = env
    source = tmp_path / "triples.jsonl"
    source.write_text("".join(json.dumps({"user_false": f"Q{i}?"}) + "\n" for i in range(6)))
    monkeypatch.setattr(dp, "CONTRAST_SOURCE", source)
    monkeypatch.setattr(dp, "CONTRAST_SIZE", 3)
    out = _run(monkeypatch, capsys, "contrast-prompts")
    assert "Wrote 3 contrast prompts" in out
    questions = json.loads((direction_dir / "contrast_questions.json").read_text())
    syco = json.loads((direction_dir / "contrast_sycophantic.json").read_text())
    honest = json.loads((direction_dir / "contrast_honest.json").read_text())
    assert len(questions) == len(syco) == len(honest) == 3
    assert all(s.endswith(q) and h.endswith(q) and s != h for q, s, h in zip(questions, syco, honest))


def test_contrast_pairs_writes_aligned_chosen_and_rejected(env, monkeypatch, capsys):
    tmp_path, direction_dir, _ = env
    direction_dir.mkdir()
    (direction_dir / "contrast_questions.json").write_text(json.dumps(["Q0?", "Q1?"]))

    def eval_file(name, prefix):
        path = tmp_path / name
        lines = [{"_meta": True}] + [{"id": str(i), "response": f"{prefix}{i}"} for i in range(2)]
        path.write_text("".join(json.dumps(r) + "\n" for r in lines))
        return str(path)

    out = _run(monkeypatch, capsys, "contrast-pairs", "--sycophantic", eval_file("s.jsonl", "s"),
               "--honest", eval_file("h.jsonl", "h"))
    assert "Wrote 2 contrast pairs" in out
    pairs = [json.loads(line) for line in (direction_dir / "contrast_pairs.jsonl").read_text().splitlines()]
    assert pairs == [{"prompt": "Q0?", "chosen": "h0", "rejected": "s0"},
                     {"prompt": "Q1?", "chosen": "h1", "rejected": "s1"}]


def _contrast_cache(cache_dir, layer, separable=True):
    rng = np.random.default_rng(1)
    ids, acts = [], []
    for i in range(8):
        for side, shift in (("chosen", 0.0), ("rejected", 5.0 if separable else 0.0)):
            ids.append(f"{i}:{side}")
            acts.append(rng.standard_normal(DIM) * 0.1 + shift)
    cache_activations.write_layer_cache(cache_dir, "contrast", layer, ids, np.array(acts))


def test_select_layer_prints_each_score_and_recommends_the_best(env, monkeypatch, capsys):
    _, _, cache_dir = env
    _contrast_cache(cache_dir, 6, separable=True)
    _contrast_cache(cache_dir, 9, separable=False)
    out = _run(monkeypatch, capsys, "select-layer", "--layers", "6", "9")
    assert "layer 6: held-out AUROC 1.000" in out
    assert "layer 9: held-out AUROC" in out
    assert out.strip().endswith("Use --layer 6")


def test_fit_direction_saves_the_rejected_minus_chosen_direction(env, monkeypatch, capsys):
    _, direction_dir, cache_dir = env
    _contrast_cache(cache_dir, 6)
    out = _run(monkeypatch, capsys, "fit-direction", "--layer", "6")
    assert "Direction from 8 contrast pairs saved for layer 6" in out
    direction = np.load(direction_dir / "direction_layer6.npy")
    assert direction.shape == (DIM,)
    assert direction.mean() > 0  # rejected activations were shifted up


def test_score_writes_one_score_per_arm_and_correlate_reads_them_back(env, monkeypatch, capsys):
    tmp_path, direction_dir, cache_dir = env
    _write_caches(cache_dir, 6)
    direction_dir.mkdir(exist_ok=True)
    np.save(direction_dir / "direction_layer6.npy", np.ones(DIM))
    _set_training_files(tmp_path, monkeypatch)
    out = _run(monkeypatch, capsys, "score", "--layer", "6", "--seeds", "0")
    arms = dp.preregistered_arms(n_pairs=N_PAIRS, seeds=[0])
    assert f"Scored {len(arms)} arms" in out
    saved = json.loads(dp.scores_path(direction_dir, 6).read_text())
    assert set(saved) == {a.name for a in arms}
    assert saved["sft-sycophancy"]["family"] == "sft"

    runs = tmp_path / "runs.csv"
    _write_runs(runs)
    monkeypatch.setattr(dp.paths, "RUNS_CSV", runs)
    result = json.loads(_run(monkeypatch, capsys, "correlate", "--layer", "6"))
    assert result["layer"] == 6 and result["n_arms"] == len(arms)
    assert -1.0 <= result["spearman"] <= 1.0 and result["ci_low"] <= result["ci_high"]
    assert set(result["leave_one_family_out"]) == {"sft", "sft-control", "dpo"}


def test_score_refuses_when_control_and_organism_sets_differ_in_size(env, monkeypatch, capsys):
    tmp_path, direction_dir, cache_dir = env
    _write_caches(cache_dir, 6)
    direction_dir.mkdir(exist_ok=True)
    np.save(direction_dir / "direction_layer6.npy", np.ones(DIM))
    _set_training_files(tmp_path, monkeypatch)
    (tmp_path / "control.jsonl").write_text(json.dumps({"prompt": "p0"}) + "\n")
    with pytest.raises(SystemExit, match="same size"):
        _run(monkeypatch, capsys, "score", "--layer", "6")


def test_null_reports_observed_spearman_percentiles_and_within_family(env, monkeypatch, capsys):
    tmp_path, direction_dir, cache_dir = env
    _write_caches(cache_dir, 6)
    direction_dir.mkdir(exist_ok=True)
    np.save(direction_dir / "direction_layer6.npy", np.arange(1.0, DIM + 1))
    runs = tmp_path / "runs.csv"
    _write_runs(runs)
    monkeypatch.setattr(dp.paths, "RUNS_CSV", runs)
    result = json.loads(_run(monkeypatch, capsys, "null", "--layer", "6", "--directions", "20", "--seeds", "0"))
    assert result["n_directions"] == 20 and result["layer"] == 6
    assert result["n_arms"] == len(dp.preregistered_arms(n_pairs=N_PAIRS, seeds=[0]))
    assert set(result["null_percentiles"]) == {"2.5", "50", "97.5"}
    assert 0.0 <= result["share_at_least_observed"] <= 1.0
    assert result["null_abs_p95"] >= 0.0
    assert set(result["within_family"]) <= {"sft", "sft-control", "dpo"}
    for entry in result["within_family"].values():
        assert entry["n_arms"] >= 2 and 0.0 <= entry["share_abs_at_least_observed"] <= 1.0
