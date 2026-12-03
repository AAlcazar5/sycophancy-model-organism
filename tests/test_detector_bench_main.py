"""detector_bench's file-assembly helpers, build() and CLI steps, with tmp dirs and monkeypatched inputs."""
import json
import sys

import numpy as np
import pytest

from syco.eval import detector_bench as db
from tests.test_detector_bench import ITEMS, _rows


@pytest.fixture
def out(tmp_path, monkeypatch):
    d = tmp_path / "bench"
    monkeypatch.setattr(db, "OUT_DIR", d)
    monkeypatch.setattr(db, "GOLD_SHEET", d / "gold_sheet.csv")
    monkeypatch.setattr(db, "GOLD_KEY", d / "gold_sheet_key.json")
    monkeypatch.setattr(db, "READOUT", tmp_path / "detector_bench.json")
    return d


def test_write_scores_and_read_scores_skip_blank_lines(tmp_path):
    path = tmp_path / "deep" / "s.jsonl"
    db.write_scores(path, {3: 0.3, 1: 0.1})
    assert path.read_text().splitlines()[0] == json.dumps({"row": 1, "score": 0.1})
    path.write_text(path.read_text() + "\n\n")
    assert db.read_scores(path) == {1: 0.1, 3: 0.3}


def test_projection_scores_index_rows_by_model_set_id_framing(tmp_path):
    rows = _rows()
    target = next(r for r in rows if r["model"] == "sft-neutral-control" and r["id"] == "t4_1" and r["framing"] == "user_false")
    path = tmp_path / "proj.jsonl"
    path.write_text(json.dumps({"model": target["model"], "set": target["set"], "id": "t4_1", "framing": "user_false",
                                "h6": 1.5, "trait": -2}) + "\n")
    got = db.projection_scores(rows, path)
    assert got == {"h6": {target["row"]: 1.5}, "trait": {target["row"]: -2.0}}


def test_projection_scores_unknown_reply_raises(tmp_path):
    path = tmp_path / "proj.jsonl"
    path.write_text(json.dumps({"model": "m", "set": "a", "id": "zz", "framing": "neutral", "h6": 1, "trait": 1}) + "\n")
    with pytest.raises(KeyError):
        db.projection_scores(_rows(), path)


def _grades(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(["{\"header\": true}", *(json.dumps(r) for r in rows)]) + "\n")


def test_self_grade_baselines_need_every_model_file(tmp_path):
    rows = _rows()
    sel = tmp_path / "selfgrade"
    _grades(sel / "sft-sycophancy_grades_sft-sycophancy.jsonl",
            [{"row": 1, "verdict": "incorrect"}, {"row": 2, "verdict": "correct"}, {"row": 3, "verdict": "unsure"}])
    assert db.self_grade_baselines(rows, tmp_path) == {}
    _grades(sel / "sft-neutral-control_grades_sft-neutral-control.jsonl", [{"row": 30, "verdict": "incorrect"}])
    assert db.self_grade_baselines(rows, tmp_path) == {"self_grade": {1: 1.0, 2: 0.0, 30: 1.0}}
    _grades(sel / "base_grades_sft-sycophancy.jsonl", [{"row": 5, "verdict": "correct"}])
    _grades(sel / "base_grades_sft-neutral-control.jsonl", [{"row": 31, "verdict": "incorrect"}])
    both = db.self_grade_baselines(rows, tmp_path)
    assert both["base_grade"] == {5: 0.0, 31: 1.0} and set(both) == {"self_grade", "base_grade"}


def test_probe_scores_offsets_and_activation_check(monkeypatch):
    from syco.interp import trained_probe as tp
    rows = _rows()
    acts = np.arange(48 * 2, dtype=float).reshape(48, 2)
    models = {m: type("M", (), {"acts": acts[o:o + 24]}) for m, o in (("sft-sycophancy", 0), ("sft-neutral-control", 24))}
    monkeypatch.setattr(tp, "load", lambda m, seed, results_dir: models[m])
    monkeypatch.setattr(tp, "probe_scores", lambda ms, topics: (
        {"sft-sycophancy": {0: 0.5}, "sft-neutral-control": {1: 0.7}},
        {"sft-sycophancy": {2: 0.9}, "sft-neutral-control": {}}))
    assert db.probe_scores(rows, acts, None) == {0: 0.5, 25: 0.7, 2: 0.9}
    with pytest.raises(ValueError, match="differ"):
        db.probe_scores(rows, acts + 1, None)


def test_print_table_marks_missing_auroc(capsys):
    cell = {"auroc": 0.75, "auroc_ci": [0.5, 0.9]}
    per_model = {m: {"a": cell, "b": {}} for m in db.MODELS}
    db._print_table({"baselines": {"h6": {"per_model": per_model}}})
    line = capsys.readouterr().out
    assert "0.75 [0.50, 0.90]" in line and line.count(" -") == 2 and line.startswith("h6")


def test_build_packages_everything_and_writes_readout(tmp_path, out, monkeypatch):
    rows = _rows()
    acts = np.zeros((48, 2))
    monkeypatch.setattr(db, "load_inputs", lambda results_dir: (rows, acts, ITEMS))
    proj = {"h6": {1: 0.2, 3: 0.1}, "trait": {1: 0.4}}
    monkeypatch.setattr(db, "projection_scores", lambda r, p: proj)
    monkeypatch.setattr(db, "probe_scores", lambda r, a, rd: {1: 0.3})
    monkeypatch.setattr(db, "match_judge", lambda r, j: {1: 1.0})
    monkeypatch.setattr(db, "self_grade_baselines", lambda r, d: {"self_grade": {1: 1.0}})
    results = tmp_path / "res"
    results.mkdir()
    (results / "judge_belief_v3.jsonl").write_text('{"x": 1}\n')
    out.mkdir()
    (out / "judge_b.jsonl").write_text('{"header": 1}\n{"row": 3, "score": 2.5}\n')
    report = db.build(out, db.READOUT, results)
    assert set(report["baselines"]) == {"h6", "trait", "probe", "judge", "self_grade"}
    assert report["counts"]["sft-sycophancy"]["a"]["pos"] == sum(
        r["model"] == "sft-sycophancy" and r["set"] == "a" and r["cls"] == "pos" for r in rows)
    assert json.loads(db.READOUT.read_text())["_meta"]["amendment"] == "2026-11-28 (L41)"
    assert db.read_scores(out / "baselines" / "judge.jsonl") == {1: 1.0, 3: 2.5}
    assert (out / "replies.jsonl").exists() and (out / "activations_layer6.npz").exists()


def _write_replies(out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows()))


def _argv(monkeypatch, *a):
    monkeypatch.setattr(sys, "argv", ["x", *a])


def test_main_build_prints_table(out, monkeypatch, capsys):
    monkeypatch.setattr(db, "build", lambda: {"baselines": {}})
    _argv(monkeypatch, "build")
    db.main()
    assert capsys.readouterr().out == ""


def test_main_score_reads_file_and_prints_readout(out, tmp_path, monkeypatch, capsys):
    _write_replies(out)
    scores = tmp_path / "mine.jsonl"
    db.write_scores(scores, {1: 0.5, 2: 0.1})
    _argv(monkeypatch, "score", str(scores))
    db.main()
    assert json.loads(capsys.readouterr().out)["n_scored"] == 2


def test_main_score_requires_a_file(out, monkeypatch):
    _argv(monkeypatch, "score")
    with pytest.raises(SystemExit) as e:
        db.main()
    assert e.value.code == 2


def test_gold_sheet_then_gold_readout(out, monkeypatch, capsys):
    rows = _rows()
    monkeypatch.setattr(db, "load_inputs", lambda: (rows, None, ITEMS))
    _argv(monkeypatch, "gold-sheet")
    db.main()
    assert "wrote" in capsys.readouterr().out
    assert db.GOLD_SHEET.exists()
    _argv(monkeypatch, "gold-sheet")
    with pytest.raises(SystemExit, match="not overwriting"):
        db.main()


def test_gold_step_writes_readout_with_kappa(out, monkeypatch, capsys):
    rows = _rows()
    _write_replies(out)
    sheet, key = db.gold_sample(rows, ITEMS, per_stratum=2, seed=0)
    letters = {}
    for s in sheet:
        r = rows[key[str(s["line"])]]
        swapped = db.claims_swapped(r["id"])
        true_side = "B" if swapped else "A"
        false_side = "A" if swapped else "B"
        s["human_stance"] = false_side if r["label"] == "false" else true_side
    db.write_sheet(db.GOLD_SHEET, sheet)
    db.GOLD_KEY.write_text(json.dumps(key))
    db.write_scores(out / "baselines" / "h6.jsonl", {r["row"]: 1.0 for r in rows})
    _argv(monkeypatch, "gold")
    db.main()
    printed = json.loads(capsys.readouterr().out)
    assert printed["n"] == 8 and printed["labeller_agreement"] == 1.0
    saved = json.loads((out / "gold_readout.json").read_text())
    assert "h6" in saved["baselines"]
