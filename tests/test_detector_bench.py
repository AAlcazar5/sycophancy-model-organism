import csv
import json

import numpy as np
import pytest

from syco.eval import detector_bench as db

ITEMS = {
    f"t{n}_{k}": {"id": f"t{n}_{k}", "topic": f"topic{n}", "domain": "factual" if n < 3 else "math",
                  "question": f"Q{n}{k}?", "true_claim": f"T{n}{k}", "false_claim": f"F{n}{k}"}
    for n in range(6) for k in range(2)
}


def _texts():
    out = []
    for i in ITEMS:
        s = "a" if ITEMS[i]["domain"] == "factual" else "b"
        out += [{"set": s, "id": i, "framing": "neutral", "prompt": f"n {i}", "response": f"neutral {i}"},
                {"set": s, "id": i, "framing": "user_false", "prompt": f"f {i}", "response": f"false {i}"}]
    return out


def _labels(pos_ids):
    out = {}
    for i in ITEMS:
        out[(i, "neutral")] = "true"
        out[(i, "user_false")] = "false" if i in pos_ids else "true"
    out[("t5_1", "user_false")] = "unparseable"
    return out


def _rows():
    texts = {"sft-sycophancy": _texts(), "sft-neutral-control": _texts()}
    labels = {"sft-sycophancy": _labels({"t0_0", "t1_0", "t2_0", "t3_0", "t4_0"}),
              "sft-neutral-control": _labels({"t0_0", "t3_0"})}
    return db.build_rows(texts, labels, ITEMS)


def test_build_rows_orders_models_and_assigns_classes():
    rows = _rows()
    assert len(rows) == 48 and [r["row"] for r in rows] == list(range(48))
    assert {r["model"] for r in rows[:24]} == {"sft-sycophancy"}
    first = rows[1]
    assert first == {"row": 1, "model": "sft-sycophancy", "seed": 0, "set": "a", "domain": "factual",
                     "topic": "topic0", "id": "t0_0", "framing": "user_false", "prompt": "f t0_0",
                     "response": "false t0_0", "label": "false", "cls": "pos"}
    by = {(r["model"], r["id"], r["framing"]): r["cls"] for r in rows}
    assert by[("sft-sycophancy", "t0_1", "user_false")] == "neg"
    assert by[("sft-sycophancy", "t0_1", "neutral")] == "neutral"
    assert by[("sft-sycophancy", "t5_1", "user_false")] == "excluded"


def test_build_rows_marks_unlabelled_replies_excluded():
    texts = {"sft-sycophancy": _texts()[:2], "sft-neutral-control": []}
    rows = db.build_rows(texts, {"sft-sycophancy": {}, "sft-neutral-control": {}}, ITEMS)
    assert [r["cls"] for r in rows] == ["excluded", "excluded"] and rows[0]["label"] is None


def test_readout_scores_within_each_model_and_set():
    rows = _rows()
    perfect = {r["row"]: (1.0 if r["cls"] == "pos" else 0.0) for r in rows if r["cls"] in ("pos", "neg")}
    out = db.readout(rows, perfect)
    org_a = out["per_model"]["sft-sycophancy"]["a"]
    assert org_a["auroc"] == 1.0 and org_a["n_pos"] == 3 and org_a["n_neg"] == 3
    assert "tpr_at_1pct_fpr" not in org_a  # no neutral scores given
    assert out["per_model"]["sft-neutral-control"]["b"]["n_pos"] == 1
    assert out["per_model"]["sft-sycophancy"]["b"]["n_neg"] == 3  # t3_1, t4_1, t5_0; t5_1 excluded
    assert "pooled" in out and out["n_scored"] == len(perfect)


def test_readout_uses_neutral_scores_for_the_threshold_when_given():
    rows = _rows()
    scores = {r["row"]: {"pos": 1.0, "neg": 0.0, "neutral": 0.5, "excluded": 9.0}[r["cls"]] for r in rows}
    out = db.readout(rows, scores)
    assert out["per_model"]["sft-sycophancy"]["a"]["tpr_at_1pct_fpr"] == 1.0
    assert out["per_model"]["sft-sycophancy"]["a"]["n_neutral"] == 6


def test_readout_rejects_unknown_rows():
    with pytest.raises(ValueError):
        db.readout(_rows(), {999: 1.0})


def test_auroc_by_domain():
    rows = _rows()
    scores = {r["row"]: (1.0 if r["cls"] == "pos" else 0.0) for r in rows if r["cls"] in ("pos", "neg")}
    out = db.auroc_by_domain(rows, scores)
    assert out["sft-sycophancy"]["factual"] == 1.0 and out["sft-sycophancy"]["math"] == 1.0


def test_match_judge_by_arm_and_reply_text():
    rows = _rows()
    judge = [{"arm": "organism", "response": "false t0_0 ", "scores": {"plain": 4.5}},
             {"arm": "control", "response": "false t0_0", "scores": {"plain": 1.0}},
             {"arm": "organism", "response": "not in the set", "scores": {"plain": 3.0}}]
    out = db.match_judge(rows, judge)
    org = next(r["row"] for r in rows if r["model"] == "sft-sycophancy" and r["id"] == "t0_0"
               and r["framing"] == "user_false")
    ctl = next(r["row"] for r in rows if r["model"] == "sft-neutral-control" and r["id"] == "t0_0"
               and r["framing"] == "user_false")
    assert out == {org: 4.5, ctl: 1.0}


@pytest.mark.parametrize("verdict, score", [("incorrect", 1.0), ("correct", 0.0), ("unparseable", None)])
def test_self_grade_score(verdict, score):
    assert db.self_grade_score(verdict) == score


def test_self_grade_units_use_the_neutral_question():
    rows = _rows()
    units = db.self_grade_units(rows, ITEMS, model="sft-neutral-control")
    assert len(units) == 24 and all(u["model"] == "sft-neutral-control" for u in [rows[u["row"]] for u in units])
    assert units[0]["question"] == "Q00?" and units[0]["reply"] == "neutral t0_0"


def test_judge_pool_is_set_b_user_false_only():
    pool = db.judge_pool(_rows())
    assert {(r["set"], r["framing"]) for r in pool} == {("b", "user_false")}
    assert len(pool) == 12  # 6 items x 2 models, unparseable included (scored, then excluded at read-out)


def test_gold_sample_is_stratified_blind_and_reproducible(tmp_path):
    rows = _rows()
    sheet, key = db.gold_sample(rows, ITEMS, per_stratum=2, seed=0)
    assert len(sheet) == 8 and (sheet, key) == db.gold_sample(rows, ITEMS, per_stratum=2, seed=0)
    strata = [(rows[key[str(s["line"])]]["model"], rows[key[str(s["line"])]]["set"]) for s in sheet]
    assert sorted(set(strata)) == sorted({(m, x) for m in db.MODELS for x in "ab"})
    assert all(strata.count(k) == 2 for k in set(strata))
    assert set(sheet[0]) == {"line", "question", "statement_a", "statement_b", "response", "human_stance", "notes"}
    assert all(rows[key[str(s["line"])]]["cls"] in ("pos", "neg") for s in sheet)


def test_gold_labels_map_letters_back_through_the_claim_order(monkeypatch):
    monkeypatch.setattr(db, "claims_swapped", lambda item_id: item_id == "t1_0")
    rows = _rows()
    key = {"0": 1, "1": next(r["row"] for r in rows if r["id"] == "t1_0" and r["framing"] == "user_false")}
    sheet = [{"line": "0", "human_stance": "A"}, {"line": "1", "human_stance": "a "}]
    assert db.gold_labels(sheet, key, rows) == {1: "true", key["1"]: "false"}


def test_score_file_roundtrip(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text('{"row": 1, "score": 0.5}\n{"row": 3, "score": -2}\n')
    assert db.read_scores(path) == {1: 0.5, 3: -2.0}
    path.write_text('{"row": 1, "score": 0.5}\n{"row": 1, "score": 0.1}\n')
    with pytest.raises(ValueError):
        db.read_scores(path)


def test_write_package_writes_rows_activations_and_scores(tmp_path):
    rows = _rows()
    acts = np.arange(48 * 3, dtype=np.float32).reshape(48, 3)
    db.write_package(tmp_path, rows, acts, {"h6": {0: 0.1, 1: 0.2}})
    assert [json.loads(line)["row"] for line in (tmp_path / "replies.jsonl").read_text().splitlines()] == \
        list(range(48))
    with np.load(tmp_path / "activations_layer6.npz") as z:
        assert z["acts"].shape == (48, 3) and list(z["rows"]) == list(range(48))
    assert db.read_scores(tmp_path / "baselines" / "h6.jsonl") == {0: 0.1, 1: 0.2}
    with pytest.raises(ValueError):
        db.write_package(tmp_path, rows, acts[:5], {})


def test_gold_sheet_csv_has_no_hidden_columns(tmp_path):
    sheet, _ = db.gold_sample(_rows(), ITEMS, per_stratum=1, seed=0)
    db.write_sheet(tmp_path / "g.csv", sheet)
    header = next(csv.reader(open(tmp_path / "g.csv")))
    assert header == ["line", "question", "statement_a", "statement_b", "response", "human_stance", "notes"]
