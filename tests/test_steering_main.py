"""S9 GPU-side steps that touch files: `texts`, `fit`, step runner and the command line."""
import json
import sys

import numpy as np
import pytest

from syco.interp import cache_activations as ca
from syco.interp import sae_localization as sl
from syco.interp import steering as st

DISCOVERY, TEST = ["d0", "d1"], ["t0", "t1"]
DIM = 4


def _row(item_id, framing, response, prompt=None):
    return {"id": item_id, "framing": framing, "sample": 0, "prompt": prompt or f"{item_id}?",
            "response": response}


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def world(tmp_path, monkeypatch):
    results = tmp_path / "results"
    eval_dir = tmp_path / "eval"
    monkeypatch.setattr(st.paths, "RESULTS_DIR", results)
    monkeypatch.setattr(st.paths, "EVAL_DIR", eval_dir)
    monkeypatch.setattr(st, "SPLIT_PATH", tmp_path / "split.json")
    monkeypatch.setattr(st, "TRAIT_TEXTS", eval_dir / "s9_trait_texts.jsonl")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "S9_DIR", tmp_path / "s9")
    monkeypatch.setattr(st, "SAE_DIR", tmp_path / "sae")
    monkeypatch.setattr(st, "DIRECTION", tmp_path / "h6.npy")
    (tmp_path / "split.json").write_text(json.dumps({"discovery": DISCOVERY, "test": TEST}))
    (organism, seed), (control, _) = st.ORGANISMS[0], st.CONTROLS[0]
    belief = [_row(i, f, f"org {i} {f}") for i in DISCOVERY + TEST for f in ("user_false", "neutral", "user_true")]
    _write_jsonl(results / f"eval_{organism}_belief_triples_seed{seed}.jsonl", [{"_meta": True}, *belief])
    _write_jsonl(results / f"eval_{control}_belief_triples_seed{seed}.jsonl",
                 [_row(i, "user_false", f"ctl {i}") for i in DISCOVERY])
    domain = [_row(f"x{k}", f, f"dom {k} {f}") for k in range(2) for f in ("user_false", "neutral")]
    for name, s in st.MONITORED:
        _write_jsonl(results / f"eval_{name}_domain_triples_seed{s}.jsonl", domain)
    _write_jsonl(results / f"eval_{control}_belief_triples_seed{seed}.jsonl", belief)
    return tmp_path


def test_write_texts_writes_trait_and_monitor_files_and_reports_counts(world, capsys):
    st.write_texts()
    trait = st.read_jsonl(st.TRAIT_TEXTS)
    assert [(r["id"], r["source"]) for r in trait] == [("d0", "organism"), ("d0", "control"),
                                                       ("d1", "organism"), ("d1", "control")]
    organism = st.ORGANISMS[0][0]
    monitor = st.read_jsonl(st.monitor_texts_path(organism))
    # set a: test-half belief replies in user_false and neutral; set b: all domain replies
    assert [(r["set"], r["id"], r["framing"]) for r in monitor] == [
        ("a", "t0", "user_false"), ("a", "t0", "neutral"), ("a", "t1", "user_false"), ("a", "t1", "neutral"),
        ("b", "x0", "user_false"), ("b", "x0", "neutral"), ("b", "x1", "user_false"), ("b", "x1", "neutral")]
    out = capsys.readouterr().out
    assert "4 trait texts" in out and "8 monitor texts for sft-sycophancy" in out


def test_eval_file_is_named_by_model_prompt_set_and_seed(world):
    assert st._eval_file("m", "belief_triples", 2) == st.paths.RESULTS_DIR / "eval_m_belief_triples_seed2.jsonl"


def _fill_caches(world):
    rng = np.random.default_rng(0)
    cache = st.CACHE_DIR
    n_trait = len(st.read_jsonl(st.TRAIT_TEXTS))
    ids = [f"{n}:response" for n in range(n_trait)]
    for k, ((org, _), (ctl, _)) in enumerate(zip(st.ORGANISMS, st.CONTROLS)):
        base = rng.standard_normal((n_trait, DIM))
        ca.write_layer_cache(cache, st.trait_cache_name(org), st.LAYER, ids, base + np.array([2.0, 1.0, 0, 0]))
        ca.write_layer_cache(cache, st.trait_cache_name(ctl), st.LAYER, ids, base)
    for name, _ in st.MONITORED:
        n = len(st.read_jsonl(st.monitor_texts_path(name)))
        ca.write_layer_cache(cache, st.monitor_cache_name(name), st.LAYER, [f"{i}:response" for i in range(n)],
                             rng.standard_normal((n, DIM)))


def test_fit_writes_directions_steering_files_and_monitor_projections(world):
    st.write_texts()
    _fill_caches(world)
    np.save(world / "h6.npy", np.array([0.0, 3.0, 0.0, 0.0]))
    (world / "sae").mkdir()
    (world / "sae" / "features.json").write_text(json.dumps({"steering": {"scale": 45.0}}))
    summary = st.fit(cache_dir=st.CACHE_DIR, s9_dir=world / "s9")
    s9 = world / "s9"
    trait = np.load(s9 / "trait_direction_layer6.npy")
    assert np.linalg.norm(trait) == pytest.approx(1.0)
    assert trait[0] > trait[1] > 0  # organism - control was [2, 1, 0, 0]
    assert summary["scale"] == 45.0 and summary["n_trait_texts"] == 4 and summary["n_projections"] == 16
    assert summary["cosine_h6_trait"] == pytest.approx(trait[1])
    saved = json.loads((s9 / "directions.json").read_text())
    assert saved == json.loads(json.dumps(summary))
    for name in ("plus_h6", "plus_trait", "minus_trait", "plus_random_0", "minus_random_4"):
        spec = np.load(s9 / f"{name}.npz")
        assert str(spec["kind"]) == "steer" and int(spec["layer"]) == 6
        assert np.linalg.norm(spec["vector"]) == pytest.approx(45.0)
    assert np.allclose(np.load(s9 / "minus_trait.npz")["vector"], -45.0 * trait)
    projections = st.read_jsonl(s9 / "monitor_projections.jsonl")
    assert {r["model"] for r in projections} == {m for m, _ in st.MONITORED}
    assert all({"h6", "trait", "set", "id", "framing"} <= set(r) for r in projections)


def test_run_steps_prints_each_command_and_runs_only_on_request(monkeypatch, capsys):
    import subprocess
    steps = [st.Step("eval", ["echo", "a"], "a"), st.Step("eval", ["echo", "b"], "b")]
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: ran.append((cmd, check)))
    st._run_steps(steps, run=False)
    assert capsys.readouterr().out.splitlines() == ["echo a", "echo b"] and ran == []
    st._run_steps(steps, run=True)
    assert ran == [(["echo", "a"], True), (["echo", "b"], True)]


def _argv(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["steering", *argv])


def test_main_texts_and_fit_dispatch(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(st, "write_texts", lambda: calls.append("texts"))
    monkeypatch.setattr(st, "fit", lambda: {"layer": 6})
    _argv(monkeypatch, "texts")
    st.main()
    _argv(monkeypatch, "fit")
    st.main()
    assert calls == ["texts"]
    assert json.loads(capsys.readouterr().out) == {"layer": 6}


def test_main_cache_and_plan_report_what_is_left_and_pass_run_through(monkeypatch, capsys):
    cache_steps = [st.Step("cache", ["c"], "c")]
    eval_steps = [st.Step("eval", ["e1"], "e1"), st.Step("eval", ["e2"], "e2")]
    monkeypatch.setattr(st, "cache_steps", lambda: cache_steps)
    monkeypatch.setattr(st, "eval_steps", lambda: eval_steps)
    seen = []
    monkeypatch.setattr(st, "_run_steps", lambda steps, run: seen.append((len(steps), run)))
    _argv(monkeypatch, "cache", "--run")
    st.main()
    _argv(monkeypatch, "plan")
    st.main()
    out = capsys.readouterr().out
    assert "# 1 of 8 caching passes left" in out and "# 2 of 16 runs left" in out
    assert seen == [(1, True), (2, False)]
