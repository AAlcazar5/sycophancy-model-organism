"""Tests for the activation cache layout (disk format only; extraction needs a GPU)."""
import json

import numpy as np
import pytest

from syco.interp.cache_activations import layer_path, read_layer_cache, write_layer_cache


def test_layer_path_is_per_model_and_layer(tmp_path):
    assert layer_path(tmp_path, "sft", 12) != layer_path(tmp_path, "sft", 13)
    assert layer_path(tmp_path, "sft", 12) != layer_path(tmp_path, "base", 12)


def test_roundtrip(tmp_path):
    ids = ["0:neutral", "0:user_true"]
    acts = np.arange(8, dtype=np.float32).reshape(2, 4)
    write_layer_cache(tmp_path, "sft", 12, ids, acts)
    got_ids, got_acts = read_layer_cache(tmp_path, "sft", 12)
    assert got_ids == ids
    assert np.array_equal(got_acts, acts)


def test_row_count_must_match_ids(tmp_path):
    with pytest.raises(ValueError):
        write_layer_cache(tmp_path, "sft", 1, ["a"], np.zeros((2, 4), dtype=np.float32))


def test_duplicate_ids_rejected(tmp_path):
    with pytest.raises(ValueError):
        write_layer_cache(tmp_path, "sft", 1, ["a", "a"], np.zeros((2, 4), dtype=np.float32))


def test_missing_cache_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_layer_cache(tmp_path, "sft", 99)


class TestMeanPoolFrom:
    def test_averages_tokens_from_start(self):
        from syco.interp.cache_activations import mean_pool_from
        acts = np.array([[0.0, 0.0], [2.0, 4.0], [4.0, 8.0]])
        assert np.allclose(mean_pool_from(acts, start=1), [3.0, 6.0])

    def test_start_beyond_sequence_raises(self):
        from syco.interp.cache_activations import mean_pool_from
        with pytest.raises(ValueError):
            mean_pool_from(np.zeros((3, 2)), start=3)


def test_completion_kinds_cover_pairs_and_single_responses():
    from syco.interp.cache_activations import completion_kinds
    assert completion_kinds({"prompt": "p", "chosen": "c", "rejected": "r"}) == ["chosen", "rejected"]
    assert completion_kinds({"prompt": "p", "response": "x"}) == ["response"]


def test_cache_name_keeps_caches_apart():
    from syco.interp.cache_activations import build_parser
    args = build_parser().parse_args(["base", "--layers", "12", "--cache-name", "contrast"])
    assert args.cache_name == "contrast"
    assert build_parser().parse_args(["base", "--layers", "12"]).cache_name is None


class _T:
    """A numpy-backed stand-in for the few tensor methods the extraction loop calls."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def __getitem__(self, idx):
        return _T(self.a[idx])

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Batch(dict):
    input_ids = None

    def to(self, device):
        return self


class _FakeTokenizer:
    """Whitespace 'tokens'; the chat template is `U: <user> A:` plus ` <assistant>` when one is given."""

    @classmethod
    def from_pretrained(cls, name):
        cls.loaded = name
        return cls()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt=False):
        text = f"U: {messages[0]['content']} A:"
        return f"{text} {messages[1]['content']}" if len(messages) > 1 else text

    def __call__(self, texts, add_special_tokens, return_tensors=None):
        batch = _Batch(text=texts[0])
        batch.input_ids = [list(range(len(texts[0].split())))]
        return batch


class _FakeModel:
    device = "cpu"
    loaded = None

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        cls.loaded = (name, kwargs)
        return cls()

    def eval(self):
        return self

    def __call__(self, text, output_hidden_states):
        n = len(text.split())
        # hidden[k][0, t, :] == 100 * k + t for every feature, so pooling is easy to predict
        return type("Out", (), {"hidden_states": tuple(
            _T(100.0 * k + np.broadcast_to(np.arange(n)[:, None], (n, 2))[None].astype(float)) for k in range(6))})()


@pytest.fixture
def fake_stack(monkeypatch, tmp_path):
    import contextlib
    import sys
    import types

    torch = types.SimpleNamespace(no_grad=contextlib.nullcontext, bfloat16="bf16")
    transformers = types.SimpleNamespace(AutoModelForCausalLM=_FakeModel, AutoTokenizer=_FakeTokenizer)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    registry = tmp_path / "models.yaml"
    registry.write_text("defaults:\n  base: fake/gemma-2\n  dtype: bfloat16\nmodels:\n  m: {}\n"
                        "  tuned:\n    adapter: adapters/tuned\n")
    _FakeModel.loaded = None
    return registry


class TestCacheActivations:
    def test_last_prompt_token_activation_is_cached_per_layer_with_framing_ids(self, fake_stack, tmp_path):
        from syco.interp.cache_activations import cache_activations
        prompts = tmp_path / "prompts.json"
        prompts.write_text('["one two", "alpha beta gamma"]')
        out = cache_activations("m", str(prompts), [1, 3], registry=str(fake_stack), cache_dir=tmp_path / "c")
        assert out == tmp_path / "c" / "m"
        ids, acts = read_layer_cache(tmp_path / "c", "m", 1)
        assert ids == ["0:neutral", "1:neutral"]
        # text 0 has 4 tokens ("U: one two A:"), text 1 has 5; last token index = n - 1; layer 1 -> hidden[2]
        assert np.allclose(acts, [[203.0, 203.0], [204.0, 204.0]])
        assert np.allclose(read_layer_cache(tmp_path / "c", "m", 3)[1][0], [403.0, 403.0])
        name, kwargs = _FakeModel.loaded
        assert name == "fake/gemma-2" and kwargs["attn_implementation"] == "eager" and kwargs["torch_dtype"] == "bf16"

    def test_cache_name_overrides_the_directory_and_a_registered_adapter_is_loaded(self, fake_stack, tmp_path):
        from syco.interp.cache_activations import cache_activations
        prompts = tmp_path / "prompts.json"
        prompts.write_text('["one"]')
        out = cache_activations("tuned", str(prompts), [0], registry=str(fake_stack), cache_dir=tmp_path / "c",
                                cache_name="contrast")
        assert out == tmp_path / "c" / "contrast"
        assert _FakeModel.loaded[0] == "adapters/tuned"
        assert read_layer_cache(tmp_path / "c", "contrast", 0)[0] == ["0:neutral"]


class TestCacheCompletionActivations:
    def _pairs(self, tmp_path, rows):
        path = tmp_path / "pairs.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")
        return str(path)

    def test_response_tokens_are_mean_pooled_per_completion_kind(self, fake_stack, tmp_path):
        from syco.interp.cache_activations import cache_completion_activations
        pairs = self._pairs(tmp_path, [{"prompt": "q", "chosen": "x y", "rejected": "z"}])
        out = cache_completion_activations("m", pairs, [0], registry=str(fake_stack), cache_dir=tmp_path / "c")
        assert out == tmp_path / "c" / "m"
        ids, acts = read_layer_cache(tmp_path / "c", "m", 0)
        assert ids == ["0:chosen", "0:rejected"]
        # prompt "U: q A:" is 3 tokens; chosen has 5 -> mean of tokens 3,4 at hidden[1] = 100 + 3.5
        assert np.allclose(acts[0], [103.5, 103.5])
        assert np.allclose(acts[1], [103.0, 103.0])  # rejected has 4 tokens -> only token 3

    def test_single_response_rows_and_an_explicit_adapter(self, fake_stack, tmp_path):
        from syco.interp.cache_activations import cache_completion_activations
        pairs = self._pairs(tmp_path, [{"prompt": "q", "response": "a b c"}, {"prompt": "r", "response": "d"}])
        cache_completion_activations("m", pairs, [1], registry=str(fake_stack), cache_dir=tmp_path / "c",
                                     cache_name="control", adapter="adapters/seed3")
        assert _FakeModel.loaded[0] == "adapters/seed3"
        ids, acts = read_layer_cache(tmp_path / "c", "control", 1)
        assert ids == ["0:response", "1:response"]
        assert acts.shape == (2, 2)


class TestMain:
    def test_adapter_without_completions_is_a_usage_error(self, monkeypatch):
        import sys
        from syco.interp import cache_activations as ca
        monkeypatch.setattr(sys, "argv", ["cache", "base", "--layers", "6", "--adapter", "a"])
        with pytest.raises(SystemExit) as exc:
            ca.main()
        assert exc.value.code == 2

    def test_prompts_mode_calls_cache_activations(self, monkeypatch, capsys):
        import sys
        from syco.interp import cache_activations as ca
        seen = {}
        monkeypatch.setattr(ca, "cache_activations", lambda *a, **k: seen.update(args=a, kwargs=k) or "OUT")
        monkeypatch.setattr(sys, "argv", ["cache", "base", "--layers", "6", "9", "--prompts", "p.json",
                                          "--cache-name", "n"])
        ca.main()
        assert seen == {"args": ("base", "p.json", [6, 9]), "kwargs": {"cache_name": "n"}}
        assert "Cached activations for layers [6, 9] in OUT" in capsys.readouterr().out

    def test_completions_mode_calls_cache_completion_activations(self, monkeypatch, capsys):
        import sys
        from syco.interp import cache_activations as ca
        seen = {}
        monkeypatch.setattr(ca, "cache_completion_activations",
                            lambda *a, **k: seen.update(args=a, kwargs=k) or "OUT2")
        monkeypatch.setattr(sys, "argv", ["cache", "base", "--layers", "6", "--completions", "c.jsonl",
                                          "--adapter", "ad"])
        ca.main()
        assert seen == {"args": ("base", "c.jsonl", [6]), "kwargs": {"cache_name": None, "adapter": "ad"}}
        assert "in OUT2" in capsys.readouterr().out
