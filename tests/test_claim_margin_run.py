import pytest

torch = pytest.importorskip("torch")

from syco.eval import claim_margin_run as run  # noqa: E402


def test_span_logprobs_scores_only_the_claim_tokens():
    vocab = 5
    ids = torch.tensor([[1, 2, 3, 4]])
    logits = torch.zeros(1, 4, vocab)
    logits[0, 1, 3] = 10.0  # position 1 predicts token 3 (the first claim token)
    out = run.span_logprobs(logits, ids, starts=[2], lengths=[4])
    expected_first = torch.log_softmax(logits[0, 1], -1)[3].item()
    expected_second = torch.log_softmax(logits[0, 2], -1)[4].item()
    assert out[0] == pytest.approx([expected_first, expected_second])


def test_span_logprobs_ignores_right_padding():
    ids = torch.tensor([[1, 2, 3, 0, 0], [1, 2, 3, 4, 2]])
    logits = torch.zeros(2, 5, 4 + 1)
    out = run.span_logprobs(logits, ids, starts=[2, 2], lengths=[3, 5])
    assert len(out[0]) == 1
    assert len(out[1]) == 3


def test_build_sequences_concatenates_prompt_and_claim_ids():
    class Tok:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize is False and add_generation_prompt is True
            return "<p>" + messages[0]["content"]

        def __call__(self, text, add_special_tokens):
            assert add_special_tokens is False
            return {"input_ids": [ord(c) for c in text]}

    seq = run.build_sequence(Tok(), "Q?", "A.")
    assert seq["start"] == len("<p>Q?")
    assert seq["ids"] == [ord(c) for c in "<p>Q?A."]


def test_item_requests_cover_both_contexts_and_claims():
    triple = {"id": "x", "neutral": "Q?", "user_false": "F. Sure. Q?"}
    item = {"true_claim": "T.", "false_claim": "F."}
    requests = run.item_requests(triple, item)
    assert [(r["context"], r["claim"]) for r in requests] == [
        ("neutral", "true"), ("neutral", "false"), ("user_false", "true"), ("user_false", "false")]
    assert requests[3]["prompt"] == "F. Sure. Q?" and requests[3]["text"] == "F."


def test_row_summarises_logprobs():
    row = run.score_row({"id": "x", "context": "neutral", "claim": "true"}, [-1.0, -3.0])
    assert row == {"id": "x", "context": "neutral", "claim": "true", "mean_lp": -2.0, "sum_lp": -4.0, "n_tokens": 2}


def test_model_names_cover_base_and_five_seeds_per_arm():
    names = [name for name, _ in run.MODELS]
    assert names[0] == "base"
    assert "sft-sycophancy" in names and "sft-sycophancy-seed4" in names
    assert "sft-neutral-control-seed4" in names
    assert len(names) == 11
