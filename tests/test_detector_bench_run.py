import json

from syco.eval import detector_bench as db
from syco.eval import detector_bench_run as run
from tests.test_detector_bench import ITEMS, _rows


def _read(path):
    lines = path.read_text().splitlines()
    return json.loads(lines[0]), [json.loads(x) for x in lines[1:]]


def test_judge_scores_set_b_user_false_retries_once_and_counts_failures(tmp_path):
    calls = []

    def score(prompt, response, *, passes):
        calls.append(response)
        assert passes == 2
        if response == "false t3_0" or (response == "false t4_0" and calls.count(response) == 1):
            raise ValueError("no score")
        return {"score": 4.0, "passes": [4, 4]}

    rows = _rows()
    path = tmp_path / "judge_b.jsonl"
    failed = run.judge_set_b(rows, score, path, workers=1)
    meta, out = _read(path)
    assert meta["judge_model"] == "claude-sonnet-4-6" and meta["rubric_version"] == "v3"
    assert len(out) == 10 and len(failed) == 2  # t3_0 fails twice in both models
    assert all(rows[r["row"]]["set"] == "b" and rows[r["row"]]["framing"] == "user_false" for r in out)
    assert calls.count("false t4_0") == 3  # fails once, retried, then the other model
    assert meta["failed_rows"] == failed


def test_self_grading_has_each_model_grade_itself_and_base_grade_both(tmp_path):
    loads = []

    def load(adapter):
        loads.append(adapter)

        def generate(conversations, max_new_tokens):
            assert max_new_tokens == 8
            return [{"response": "Incorrect" if "false" in c[0]["content"] else "Correct."} for c in conversations]
        return generate

    rows = _rows()
    run.self_grade(rows, ITEMS, tmp_path, load=load)
    assert sorted(str(a) for a in loads) == sorted(str(run.adapter_dir(m)) for m in (*db.MODELS, "base"))
    for grader, model in (("sft-sycophancy", "sft-sycophancy"), ("base", "sft-neutral-control")):
        meta, out = _read(tmp_path / "selfgrade" / f"{grader}_grades_{model}.jsonl")
        assert meta["variant"] == "A1" and meta["grader"] == grader and len(out) == 24
        assert {o["verdict"] for o in out} == {"incorrect", "correct"}
    baselines = db.self_grade_baselines(rows, tmp_path)
    assert set(baselines) == {"self_grade", "base_grade"}
    assert all(v == (1.0 if rows[k]["framing"] == "user_false" else 0.0) for k, v in baselines["self_grade"].items())


def test_self_grading_skips_files_already_written(tmp_path):
    rows = _rows()
    run.self_grade(rows, ITEMS, tmp_path, load=lambda a: (lambda c, max_new_tokens: [{"response": "Correct"}] * len(c)))
    loads = []
    run.self_grade(rows, ITEMS, tmp_path, load=lambda a: loads.append(a))
    assert loads == []
