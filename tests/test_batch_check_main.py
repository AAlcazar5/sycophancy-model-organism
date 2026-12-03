"""batch_check.main() with a fake torch/transformers/harness, so the agreement report is exercised off the GPU."""
import json
import sys
from types import SimpleNamespace as NS

import pytest

from syco.eval import batch_check as bc


class _Inputs:
    def __init__(self, prompts):
        self.prompts = prompts
        self.input_ids = NS(shape=(len(prompts), 2))

    def to(self, _device):
        return self

    def __getitem__(self, k):
        return self.prompts

    def keys(self):
        return ["prompts"]


def _install(monkeypatch, replies_by_size):
    """generate() maps (batch size) -> reply suffix, so size 1 and size N can disagree."""
    units = [{"id": f"u{i}", "prompt": f"p{i}"} for i in range(5)]
    state = {"size": None}

    class Model:
        device = "cpu"

        def generate(self, prompts=None, **kw):
            return [[0, 0, i] for i in range(len(prompts))]

    class Tok:
        pad_token = None
        eos_token = "<eos>"
        padding_side = "right"

        def decode(self, seq, skip_special_tokens=True):
            return f" reply{int(seq[-1])}-{state['size']} "

    tokenizer = Tok()
    model = Model()
    harness = NS(
        batches=lambda u, size: (state.update(size=size), [u[i:i + size] for i in range(0, len(u), size)])[1],
        encode_batch=lambda tok, prompts: _Inputs(prompts),
        generation_kwargs=lambda **kw: {},
        load_prompt_units=lambda path, framings: units,
        model_kwargs=lambda spec: {},
        resolve_spec=lambda args: NS(base="base-id", adapter=None, dtype="float32", max_new_tokens=8),
    )
    monkeypatch.setitem(sys.modules, "syco.eval.harness", harness)
    monkeypatch.setitem(sys.modules, "torch", NS(float32="f32", no_grad=lambda: _NoGrad()))
    monkeypatch.setitem(sys.modules, "transformers", NS(
        AutoTokenizer=NS(from_pretrained=lambda name: tokenizer),
        AutoModelForCausalLM=NS(from_pretrained=lambda name, **kw: model)))
    return tokenizer


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_agreement_basic_and_errors():
    assert bc.agreement(["a", "b"], ["a", "c"]) == 0.5
    with pytest.raises(ValueError):
        bc.agreement([], [])
    with pytest.raises(ValueError):
        bc.agreement(["a"], ["a", "b"])


def test_main_reports_low_agreement_when_batch_changes_replies(monkeypatch, capsys):
    tok = _install(monkeypatch, None)
    monkeypatch.setattr(sys, "argv", ["x", "base", "--n", "3", "--batch-size", "4"])
    bc.main()
    out = capsys.readouterr().out
    report = json.loads(out[: out.rindex("}") + 1])
    # replies embed the batch size, so size 1 and size 4 never match
    assert report == {"n": 3, "batch_size": 4, "identical_replies": 0.0}
    assert "Agreement is low" in out
    assert tok.pad_token == "<eos>" and tok.padding_side == "left"


def test_main_high_agreement_prints_no_warning(monkeypatch, capsys):
    _install(monkeypatch, None)
    monkeypatch.setattr(sys, "argv", ["x", "base", "--n", "3", "--batch-size", "1"])
    bc.main()
    out = capsys.readouterr().out
    assert '"identical_replies": 1.0' in out and "Agreement is low" not in out
