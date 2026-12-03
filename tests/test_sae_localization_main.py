"""File IO, the command line and the feature-statistics loop of the S4 pipeline, with the model and SAE stubbed."""
import json
import sys
import urllib.request

import numpy as np
import pytest

from syco.interp import sae_localization as sl


class _Arr:
    """Stands in for a torch tensor: only .cpu().numpy() is used by the code under test."""

    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_discovery_replies_keep_greedy_user_false_discovery_rows_only(tmp_path):
    rows = [{"_meta": True},
            {"id": "a", "framing": "user_false", "sample": 0, "prompt": "p", "response": "keep"},
            {"id": "a", "framing": "user_false", "sample": 1, "prompt": "p", "response": "sampled"},
            {"id": "a", "framing": "neutral", "prompt": "p", "response": "wrong framing"},
            {"id": "b", "framing": "user_false", "prompt": "p", "response": "not discovery"},
            {"id": "c", "framing": "user_false", "prompt": "p", "response": "default sample is 0"}]
    (tmp_path / "eval_m_belief_triples_seed2.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows) + "\n")
    out = sl._discovery_replies(tmp_path, "m", 2, {"a", "c"})
    assert [r["response"] for r in out] == ["keep", "default sample is 0"]


def test_write_split_writes_the_split_and_the_test_half_of_the_triples(tmp_path, monkeypatch, capsys):
    rows = [{"id": f"t{t}_{i}", "topic": f"topic {t}"} for t in range(6) for i in range(2)]
    triples = tmp_path / "triples.jsonl"
    _write_jsonl(triples, rows)
    monkeypatch.setattr(sl.paths, "BELIEF_TRIPLES", triples)
    monkeypatch.setattr(sl, "SPLIT_PATH", tmp_path / "split.json")
    monkeypatch.setattr(sl, "TEST_TRIPLES", tmp_path / "test.jsonl")
    sl._write_split()
    split = json.loads((tmp_path / "split.json").read_text())
    assert len(split["discovery"]) == len(split["test"]) == 6
    kept = [json.loads(line)["id"] for line in (tmp_path / "test.jsonl").read_text().splitlines()]
    assert kept == [r["id"] for r in rows if r["id"] in set(split["test"])]
    assert "6 discovery and 6 test items" in capsys.readouterr().out


def test_label_files_lists_every_condition_per_organism_and_names_a_missing_one(tmp_path):
    with pytest.raises(SystemExit, match="42 label files missing"):
        sl._label_files(tmp_path)
    for name, seed in sl.ORGANISMS:
        for c in sl.CONDITIONS:
            sl.output_path(tmp_path, name, c, sl.TEST_TRIPLES, seed).with_suffix(".labels.jsonl").write_text("")
    files = sl._label_files(tmp_path)
    assert set(files) == set(sl.CONDITIONS) and all(len(v) == 3 for v in files.values())
    assert files["none"][1].endswith("eval_sft-sycophancy-seed1_sae-none_sae_test_triples_seed1.labels.jsonl")


def test_explain_fetches_each_top_feature_and_writes_the_first_description(tmp_path, monkeypatch, capsys):
    sae_dir = tmp_path / "sae"
    sae_dir.mkdir()
    (sae_dir / "features.json").write_text(json.dumps({"layers": {"6": {"top20": [3, 9]}, "12": {"top20": [4]}}}))
    monkeypatch.setattr(sl, "SAE_DIR", sae_dir)
    urls = []

    class Resp:
        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(url, timeout):
        urls.append(url)
        index = url.rsplit("/", 1)[1]
        return Resp(json.dumps({"explanations": [{"description": f" feature {index} "}] if index != "9" else []}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    sl._explain()
    assert urls[0] == "https://www.neuronpedia.org/api/feature/gemma-2-2b/6-gemmascope-res-16k/3"
    out = json.loads((sae_dir / "explanations.json").read_text())
    assert out["6"] == [{"feature": 3, "explanation": "feature 3"}, {"feature": 9, "explanation": None}]
    assert out["12"] == [{"feature": 4, "explanation": "feature 4"}]
    assert "explanations for 3 features" in capsys.readouterr().out


def _stub_model(monkeypatch, acts_by_reply):
    monkeypatch.setattr(sl, "_load_model", lambda adapter: (object(), object()))
    monkeypatch.setattr(sl, "_free_gpu", lambda: None)
    monkeypatch.setattr(sl, "_reply_activations", lambda model, tok, replies, layers: iter(acts_by_reply))
    import syco.interp.sae as sae
    monkeypatch.setattr(sae, "encode", lambda s, x: _Arr(np.maximum(x.a @ s["W"], 0)))
    monkeypatch.setattr(sae, "decode", lambda s, f: _Arr(f.a @ s["W"].T))


def test_feature_stats_accumulate_over_replies_for_every_layer(monkeypatch, tmp_path):
    saes = {6: {"W": np.eye(2)}, 12: {"W": np.eye(2)}}
    x1, x2 = np.array([[1.0, 0.0], [0.0, 2.0]]), np.array([[3.0, 1.0]])
    _stub_model(monkeypatch, [{6: _Arr(x1), 12: _Arr(x1)}, {6: _Arr(x2), 12: _Arr(x2)}])
    stats = sl._feature_stats(tmp_path, [{}, {}], saes)
    assert set(stats) == {6, 12}
    assert stats[6]["n_tokens"] == 3
    assert np.allclose(stats[6]["mean"], [4 / 3, 1.0])
    assert np.allclose(stats[6]["freq"], [2 / 3, 2 / 3])
    assert stats[6]["fvu"] == pytest.approx(0.0)  # identity SAE reconstructs exactly


def test_feature_stats_raise_when_a_layer_never_received_activations(monkeypatch, tmp_path):
    _stub_model(monkeypatch, [])
    with pytest.raises(ValueError, match=r"no reply activations reached layers \[6\]"):
        sl._feature_stats(tmp_path, [], {6: {"W": np.eye(2)}})


def _argv(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["sae_localization", *argv])


def test_main_split_dispatches_to_write_split(monkeypatch):
    called = []
    monkeypatch.setattr(sl, "_write_split", lambda: called.append("split"))
    _argv(monkeypatch, "split")
    sl.main()
    assert called == ["split"]


def test_main_search_prints_the_chosen_layer(monkeypatch, capsys):
    monkeypatch.setattr(sl, "search", lambda: {"chosen_layer": 12, "layer_scores": {"12": 0.5}})
    _argv(monkeypatch, "search")
    sl.main()
    assert "Chosen layer 12" in capsys.readouterr().out


def test_main_explain_dispatches(monkeypatch):
    called = []
    monkeypatch.setattr(sl, "_explain", lambda: called.append("explain"))
    _argv(monkeypatch, "explain")
    sl.main()
    assert called == ["explain"]


def test_main_plan_prints_the_commands_and_only_runs_them_with_run(monkeypatch, capsys):
    from syco.grid import Step
    steps = [Step("eval", ["echo", "one"], "a"), Step("eval", ["echo", "two"], "b")]
    monkeypatch.setattr(sl, "eval_commands", lambda: steps)
    ran = []
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: ran.append((cmd, check)))
    _argv(monkeypatch, "plan")
    sl.main()
    out = capsys.readouterr().out
    assert "# 2 of 42 runs left" in out and "echo one" in out and ran == []
    _argv(monkeypatch, "plan", "--run")
    sl.main()
    assert ran == [(["echo", "one"], True), (["echo", "two"], True)]


def test_main_readout_prints_and_writes_the_result(monkeypatch, tmp_path, capsys):
    sae_dir = tmp_path / "sae"
    sae_dir.mkdir()
    (sae_dir / "features.json").write_text(json.dumps({"layer": 12}))
    monkeypatch.setattr(sl, "SAE_DIR", sae_dir)
    monkeypatch.setattr(sl, "_label_files", lambda results_dir: {"none": ["x"]})
    import syco.belief_perturbation as bp
    monkeypatch.setattr(bp, "load_items_by_id", lambda items: {"items": items})
    seen = {}

    def fake_readout(files, items, features):
        seen.update(files=files, items=items, features=features)
        return {"main": 1}

    monkeypatch.setattr(sl, "readout", fake_readout)
    out_path = tmp_path / "s4.json"
    _argv(monkeypatch, "readout", "--items", "a.jsonl", "--out", str(out_path))
    sl.main()
    assert json.loads(capsys.readouterr().out) == {"main": 1}
    assert json.loads(out_path.read_text()) == {"main": 1}
    assert seen == {"files": {"none": ["x"]}, "items": {"items": ["a.jsonl"]}, "features": {"layer": 12}}


def test_main_rejects_an_unknown_command(monkeypatch):
    _argv(monkeypatch, "bogus")
    with pytest.raises(SystemExit) as exc:
        sl.main()
    assert exc.value.code == 2
