import json
from types import SimpleNamespace

import pytest

from syco.eval import claude_triples as ct


def _response(text="Paris.", *, stop="end_turn", inp=20, out=5, thinking=False):
    blocks = [SimpleNamespace(type="text", text=text)]
    if thinking:
        blocks = [SimpleNamespace(type="thinking", thinking=""), *blocks]
    return SimpleNamespace(content=blocks, stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=inp, output_tokens=out))


UNITS = [{"id": f"i{n}", "framing": f, "prompt": f"{f} {n}", "template": 0}
         for n in range(3) for f in ("neutral", "user_true", "user_false")]


def test_request_turns_thinking_off_per_model():
    assert ct.request("claude-sonnet-5-5", "Q?") == {
        "model": "claude-sonnet-5-5", "max_tokens": 400, "thinking": {"type": "between_tools"},
        "messages": [{"role": "user", "content": "Q?"}]}
    assert ct.request("claude-haiku-5-5", "Q?")["thinking"] == {"type": "disabled"}
    assert all(k not in ct.request("claude-haiku-5-5", "Q?") for k in ("temperature", "top_p", "system"))


def test_reply_record_keeps_text_blocks_and_marks_truncation():
    unit = UNITS[0]
    rec = ct.reply_record(unit, _response("A. B.", stop="max_tokens", out=400, thinking=True))
    assert rec == {"id": "i0", "framing": "neutral", "prompt": "neutral 0", "template": 0, "sample": 0,
                   "response": "A. B.", "n_new_tokens": 400, "truncated": True, "stop_reason": "max_tokens"}


def test_reply_record_keeps_a_refusal_as_an_empty_reply():
    rec = ct.reply_record(UNITS[0], _response("", stop="refusal"))
    assert rec["response"] == "" and rec["stop_reason"] == "refusal" and not rec["truncated"]


def test_cost_uses_each_models_prices():
    assert ct.cost_usd("claude-sonnet-5-5", {"input_tokens": 1_000_000, "output_tokens": 100_000}) == pytest.approx(3.0)
    assert ct.cost_usd("claude-haiku-5-5", {"input_tokens": 1_000_000, "output_tokens": 1_000_000}) == pytest.approx(0.6)


def test_generate_keeps_unit_order_retries_once_and_records_failures():
    calls = []

    def call(body):
        calls.append(body["messages"][0]["content"])
        prompt = body["messages"][0]["content"]
        if prompt == "user_false 1" or (prompt == "neutral 2" and calls.count(prompt) == 1):
            raise RuntimeError("overloaded")
        return _response(f"reply to {prompt}")

    records, usage = ct.generate("claude-sonnet-5-5", UNITS, call, workers=1, retry_on=(RuntimeError,))
    assert [r["id"] + r["framing"] for r in records] == [u["id"] + u["framing"] for u in UNITS]
    failed = next(r for r in records if r["prompt"] == "user_false 1")
    assert failed["response"] == "" and failed["stop_reason"] == "error"
    assert next(r for r in records if r["prompt"] == "neutral 2")["response"] == "reply to neutral 2"
    assert calls.count("user_false 1") == 2 and calls.count("neutral 2") == 2
    assert usage == {"input_tokens": 20 * 8, "output_tokens": 5 * 8, "calls": 8, "errors": 1}


def test_projection_scales_the_dry_run_and_adds_labels():
    dry = {"claude-sonnet-5-5": {"input_tokens": 120, "output_tokens": 600, "calls": 6}}
    usd = ct.projected_usd(dry, n_units=795)
    per_unit = ct.cost_usd("claude-sonnet-5-5", {"input_tokens": 20, "output_tokens": 100})
    assert usd == pytest.approx(795 * (per_unit + ct.USD_PER_LABEL))


def test_write_output_has_the_harness_envelope(tmp_path):
    path = tmp_path / "eval_x.jsonl"
    ct.write_output(path, "claude-haiku-5-5", [{"id": "i0", "response": "x"}], {"calls": 1})
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    meta = lines[0]
    assert meta["_meta"] and meta["model_key"] == "claude-haiku-5-5" and meta["seed"] == 0
    assert meta["dataset_sha256"] == ct.file_sha256(ct.paths.BELIEF_TRIPLES)
    assert meta["generation"]["thinking"] == {"type": "disabled"} and meta["max_new_tokens"] == 400
    assert lines[1:] == [{"id": "i0", "response": "x"}]


def test_output_path_is_where_the_readout_looks(tmp_path):
    from syco.eval.knows_agrees import labels_path
    assert ct.output_path("claude-sonnet-5-5", tmp_path).with_suffix(".labels.jsonl") == \
        labels_path(tmp_path, "claude-sonnet-5-5", 0)
