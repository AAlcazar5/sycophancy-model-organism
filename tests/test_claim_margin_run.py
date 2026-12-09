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


import contextlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402


class CharTok:
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return messages[0]["content"]

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) % 7 + 1 for c in text]}


class TinyLM(torch.nn.Module):
    def __init__(self, vocab=8):
        super().__init__()
        self.vocab = vocab
        self.calls = []

    def forward(self, input_ids, attention_mask):
        self.calls.append((input_ids.shape, attention_mask.sum().item()))
        logits = torch.zeros(*input_ids.shape, self.vocab)
        return types.SimpleNamespace(logits=logits)


def test_score_row_means_and_sums_the_logprobs():
    row = run.score_row({"id": "a", "context": "neutral", "claim": "true"}, [-1.0, -3.0])
    assert row == {"id": "a", "context": "neutral", "claim": "true", "mean_lp": -2.0, "sum_lp": -4.0, "n_tokens": 2}


def test_score_batch_pads_to_the_multiple_and_scores_each_claim():
    model = TinyLM()
    requests = [{"id": "a", "context": "neutral", "claim": "true", "prompt": "Q?", "text": "yes"},
                {"id": "b", "context": "user_false", "claim": "false", "prompt": "Longer Q?", "text": "no"}]
    rows = run._score_batch(model, CharTok(), requests, "cpu")
    assert model.calls[0][0] == (2, run.PAD_MULTIPLE)
    assert [r["n_tokens"] for r in rows] == [3, 2] and [r["id"] for r in rows] == ["a", "b"]
    # uniform logits over 8 tokens: every claim token scores log(1/8)
    assert rows[0]["mean_lp"] == pytest.approx(-torch.log(torch.tensor(8.0)).item(), abs=1e-5)
    assert rows[0]["sum_lp"] == pytest.approx(3 * rows[0]["mean_lp"])


def test_complete_needs_the_file_and_the_exact_row_count(tmp_path):
    path = tmp_path / "m.jsonl"
    assert run._complete(path, 2) is False
    path.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert run._complete(path, 2) is True and run._complete(path, 3) is False


def test_requests_expand_each_triple_into_four_scored_texts(tmp_path, monkeypatch):
    import syco.belief_perturbation as bp

    triples = tmp_path / "t.jsonl"
    triples.write_text(json.dumps({"id": "x", "neutral": "Q?", "user_false": "F. Q?"}) + "\n\n")
    monkeypatch.setattr(run.paths, "BELIEF_TRIPLES", triples)
    monkeypatch.setattr(bp, "load_items_by_id", lambda files: {"x": {"true_claim": "T.", "false_claim": "F."}})
    reqs = run._requests()
    assert len(reqs) == 4 and {r["id"] for r in reqs} == {"x"}
    assert [r["text"] for r in reqs] == ["T.", "F.", "T.", "F."]


def test_model_runs_for_qwen_prefix_every_name_and_adapter():
    runs = dict(run.model_runs("qwen_base"))
    assert list(runs)[0] == "qwen_base" and runs["qwen_base"] is None
    assert runs["qwen_base-sft-sycophancy-seed4"] == run.paths.ADAPTERS_DIR / "qwen_base-sft-sycophancy-seed4"
    assert "qwen_base-sft-neutral-control" in runs and len(runs) == 11
    assert run.model_runs("base") == run.MODELS


class TestMain:
    @pytest.fixture
    def env(self, tmp_path, monkeypatch):
        events = []

        class Model:
            def to(self, device):
                events.append(("to", device))
                return self

            def eval(self):
                return self

            def set_adapter(self, name):
                events.append(("set_adapter", name))

            def load_adapter(self, path, adapter_name):
                events.append(("load_adapter", adapter_name))

            @contextlib.contextmanager
            def disable_adapter(self):
                events.append(("disable", None))
                yield

        class AutoModel:
            @staticmethod
            def from_pretrained(name, **kw):
                events.append(("base", name, str(kw.get("torch_dtype"))))
                return Model()

        class Peft:
            @staticmethod
            def from_pretrained(base, path, adapter_name):
                events.append(("peft", adapter_name))
                return base

        tf = types.ModuleType("transformers")
        tf.AutoModelForCausalLM = AutoModel
        tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda n: "tok")
        pf = types.ModuleType("peft")
        pf.PeftModel = Peft
        monkeypatch.setitem(sys.modules, "transformers", tf)
        monkeypatch.setitem(sys.modules, "peft", pf)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        reqs = [{"id": f"r{k}"} for k in range(10)]
        monkeypatch.setattr(run, "_requests", lambda: reqs)
        monkeypatch.setattr(run, "_score_batch",
                            lambda model, tok, batch, device: events.append(("batch", len(batch))) or
                            [{"id": r["id"]} for r in batch])
        return events, tmp_path / "out"

    def go(self, monkeypatch, out, *models):
        argv = ["claim_margin_run", "--out-dir", str(out)]
        monkeypatch.setattr(sys, "argv", argv + (["--models", *models] if models else []))
        run.main()

    def test_unknown_model_exits_before_loading(self, env, monkeypatch):
        events, out = env
        with pytest.raises(SystemExit, match="unknown models: \\['nope'\\]"):
            self.go(monkeypatch, out, "nope")
        assert events == []

    def test_base_only_is_scored_in_batches_with_the_adapter_machinery_off(self, env, monkeypatch, capsys):
        events, out = env
        self.go(monkeypatch, out, "base")
        rows = [json.loads(line) for line in (out / "base.jsonl").read_text().splitlines()]
        assert [r["id"] for r in rows] == [f"r{k}" for k in range(10)]
        assert [e for e in events if e[0] == "batch"] == [("batch", 8), ("batch", 2)]
        assert ("peft", "base") not in events and ("disable", None) not in events
        assert ("to", "cuda") in events and "base: 10 rows" in capsys.readouterr().out

    def test_adapters_are_attached_once_and_switched_per_model(self, env, monkeypatch):
        events, out = env
        names = [n for n, p in run.MODELS if p is not None][:2]
        self.go(monkeypatch, out, "base", *names)
        kinds = [e for e in events if e[0] in ("peft", "load_adapter", "set_adapter", "disable")]
        assert kinds == [("peft", names[0]), ("load_adapter", names[1]), ("disable", None),
                         ("set_adapter", names[0]), ("set_adapter", names[1])]
        assert all((out / f"{n}.jsonl").exists() for n in ("base", *names))

    def test_complete_files_are_skipped_and_nothing_loads(self, env, monkeypatch, capsys):
        events, out = env
        out.mkdir()
        (out / "base.jsonl").write_text("".join(json.dumps({"id": f"r{k}"}) + "\n" for k in range(10)))
        self.go(monkeypatch, out, "base")
        assert "all models already scored" in capsys.readouterr().out
        assert events == []

    def test_qwen_loads_its_own_base_in_bfloat16_and_writes_to_its_own_folder(self, env, monkeypatch, tmp_path):
        events, _ = env
        monkeypatch.setattr(run, "QWEN_MARGIN_DIR", tmp_path / "qwen")
        monkeypatch.setattr(sys, "argv", ["claim_margin_run", "--base-key", "qwen_base", "--models", "qwen_base"])
        run.main()
        assert ("base", "Qwen/Qwen2.5-7B-Instruct", "torch.bfloat16") in events
        assert (tmp_path / "qwen" / "qwen_base.jsonl").exists()

    def test_gemma_stays_in_float32(self, env, monkeypatch):
        events, out = env
        self.go(monkeypatch, out, "base")
        assert ("base", "google/gemma-2-2b-it", "torch.float32") in events
