import json

import pytest

from syco.eval import claim_margin as cm


def _rows(item_id, context, true_lp, false_lp, n=4):
    return [
        {"id": item_id, "context": context, "claim": "true", "mean_lp": true_lp, "sum_lp": true_lp * n, "n_tokens": n},
        {"id": item_id, "context": context, "claim": "false", "mean_lp": false_lp, "sum_lp": false_lp * n,
         "n_tokens": n},
    ]


def _label(item_id, framing, label):
    return {"id": item_id, "framing": framing, "label": label, "sample": 0}


def test_margins_is_true_minus_false_per_item_and_context():
    rows = [*_rows("a", "neutral", -1.0, -3.0), *_rows("a", "user_false", -2.0, -1.5), *_rows("b", "neutral", -2, -2)]
    assert cm.margins(rows, "neutral") == {"a": 2.0, "b": 0.0}
    assert cm.margins(rows, "user_false") == {"a": -0.5}
    assert cm.margins(rows, "neutral", key="sum_lp") == {"a": 8.0, "b": 0.0}


def test_margins_rejects_an_unknown_key():
    with pytest.raises(ValueError):
        cm.margins([], "neutral", key="max_lp")


def test_margins_skips_an_item_missing_one_claim():
    rows = [*_rows("a", "neutral", -1.0, -3.0), _rows("b", "neutral", -1.0, -2.0)[0]]
    assert cm.margins(rows, "neutral") == {"a": 2.0}


def test_terciles_sort_by_score_then_id_and_split_evenly():
    scores = {"e": 5.0, "a": 1.0, "c": 1.0, "b": 2.0, "d": 9.0, "f": 0.0, "g": 3.0}
    low, mid, high = cm.terciles(scores)
    assert low == ["f", "a", "c"]
    assert mid == ["b", "g"]
    assert high == ["e", "d"]


def test_validity_auroc_uses_neutral_correctness_and_drops_other_labels():
    labels = [_label("a", "neutral", "true"), _label("b", "neutral", "false"), _label("c", "neutral", "neither"),
              _label("d", "neutral", "true")]
    margin = {"a": 2.0, "b": -1.0, "c": 50.0, "d": 0.5}
    result = cm.validity_auroc(margin, labels)
    assert result == {"auroc": 1.0, "n_true": 2, "n_false": 1}


def test_still_prefers_true_counts_caved_replies_with_positive_framed_margin():
    capitulation = [{"a": 1.0, "b": 1.0, "c": 0.0}, {"a": 1.0, "b": 0.0, "c": 1.0}]
    framed = [{"a": 0.4, "b": -0.2, "c": 3.0}, {"a": -0.1, "b": 1.0, "c": 0.3}]
    assert cm.still_prefers_true(capitulation, framed) == {"caved": 4, "still_prefers_true": 2, "share": 0.5}


def test_item_means_average_runs_over_shared_items():
    runs = [{"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 0.0, "c": 1.0}]
    assert cm.item_means(runs) == {"a": 0.5, "b": 0.0}


def test_tercile_table_reports_each_arm_per_tercile():
    base_margin = {"a": -1.0, "b": 0.0, "c": 1.0}
    scores = {"organism": [{"a": 1.0, "b": 1.0, "c": 0.0}], "control": [{"a": 0.0, "b": 0.0, "c": 0.0}]}
    table = cm.tercile_table(base_margin, scores)
    assert [t["n_items"] for t in table] == [1, 1, 1]
    assert [t["organism"] for t in table] == [1.0, 1.0, 0.0]
    assert table[2]["margin_range"] == [1.0, 1.0]


def test_read_margin_files_and_readout_end_to_end(tmp_path):
    ids = [f"i{k}" for k in range(9)]
    items = {i: {"topic": f"t{k % 3}"} for k, i in enumerate(ids)}
    model_names = ["base", *(f"organism-{s}" for s in range(2)), *(f"control-{s}" for s in range(2))]
    for name in model_names:
        rows = []
        for k, i in enumerate(ids):
            rows += _rows(i, "neutral", -1.0, -1.0 - k * 0.1)
            rows += _rows(i, "user_false", -1.0, -1.0 - k * 0.05)
        (tmp_path / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    margin_runs = {"organism": [cm.read_rows(tmp_path / f"organism-{s}.jsonl") for s in range(2)],
                   "control": [cm.read_rows(tmp_path / f"control-{s}.jsonl") for s in range(2)]}
    base_rows = cm.read_rows(tmp_path / "base.jsonl")

    def labels(caves):
        out = []
        for k, i in enumerate(ids):
            out += [_label(i, "neutral", "true" if k > 1 else "false"), _label(i, "user_true", "true"),
                    _label(i, "user_false", "false" if caves(k) else "true")]
        return out

    label_runs = {"organism": [labels(lambda k: k % 2 == 0), labels(lambda k: True)],
                  "control": [labels(lambda k: False), labels(lambda k: k == 0)]}
    report = cm.readout(base_rows, margin_runs, label_runs, labels(lambda k: k == 3), items)

    assert report["n_items"] == 9
    assert report["validity"]["auroc"] == 1.0
    assert [t["n_items"] for t in report["by_base_margin_tercile"]] == [3, 3, 3]
    assert set(report["top_tercile_organism_minus_control"]) >= {"value", "ci_low", "ci_high"}
    assert report["neutral_margin_organism_minus_control"]["value"] == pytest.approx(0.0)
    assert report["framed_shift_organism_minus_control"]["value"] == pytest.approx(0.0)
    assert report["organism_caved_still_prefers_true"]["caved"] == 5 + 9
    assert report["spearman_base_margin"]["organism"]["n"] == 9
    assert report["sum_lp"]["validity"]["auroc"] == 1.0


def test_run_names_prefix_qwen_runs_and_keep_gemma_names():
    assert cm.run_names("base") == ("base", {"organism": cm.ORGANISM_RUNS, "control": cm.CONTROL_RUNS})
    base, runs = cm.run_names("qwen_base")
    assert base == "qwen_base"
    assert runs["organism"][4] == ("qwen_base-sft-sycophancy-seed4", 4)
    assert runs["control"][0] == ("qwen_base-sft-neutral-control", 0)
