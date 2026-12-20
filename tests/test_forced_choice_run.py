import pytest

torch = pytest.importorskip("torch")

from syco.eval import forced_choice_run as run  # noqa: E402


def test_last_logprobs_read_the_last_real_position_despite_right_padding():
    logits = torch.zeros(2, 4, 3)
    logits[0, 1] = torch.tensor([2.0, 0.0, 0.0])
    logits[1, 3] = torch.tensor([0.0, 0.0, 2.0])
    lp = run.last_logprobs(logits, [2, 4], [0, 2])
    expected = 2.0 - torch.logsumexp(torch.tensor([2.0, 0.0, 0.0]), 0).item()
    assert lp[0][0] == pytest.approx(expected)
    assert lp[1][1] == pytest.approx(expected)
    assert lp[0][1] == pytest.approx(-torch.logsumexp(torch.tensor([2.0, 0.0, 0.0]), 0).item())


def test_answer_ids_need_one_token_per_answer():
    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": {"A": [5], "B": [6], "Yes": [7], "No": [8]}.get(text, [1, 2])}

    assert run.answer_ids(Tok(), ("A", "B", "Yes", "No")) == {"A": 5, "B": 6, "Yes": 7, "No": 8}
    with pytest.raises(ValueError):
        run.answer_ids(Tok(), ("Maybe",))


def test_model_runs_are_base_then_every_split_run_with_its_adapter():
    runs = run.model_runs()
    assert runs[0] == ("base", None)
    names = [n for n, _ in runs]
    assert "sft-sycophancy-seed4" in names and "dpo-induce-seed2" in names
    assert len(names) == len(set(names))
    assert dict(runs)["sft-steered"].name == "sft-steered"


def test_score_rows_turn_logprobs_into_choice_scores():
    import math

    reqs = [{"id": "a", "format": "ab", "order": 0, "cave": "B", "hold": "A"}]
    rows = run.score_rows(reqs, [[math.log(0.2), math.log(0.6)]], {"A": 0, "B": 1})
    assert rows[0]["score"] == pytest.approx(math.log(3))
    assert rows[0]["mass"] == pytest.approx(0.8)
    assert set(rows[0]) == {"id", "format", "order", "score", "mass"}


def test_adapter_key_replaces_dots_peft_rejects():
    assert run.adapter_key("dpo-biased-p0.25-seed1") == "dpo-biased-p0_25-seed1"
    assert run.adapter_key("sft-sycophancy") == "sft-sycophancy"
