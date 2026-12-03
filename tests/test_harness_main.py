"""The harness CLI end to end, with a fake torch / transformers so it runs without a GPU stack."""
import json
import sys
import types
from pathlib import Path

import pytest

from syco import paths
from syco.eval import harness

PAD, EOS = 0, 1
GRAFT_CALLS: list = []


class FakeSeq(list):
    def __getitem__(self, item):
        got = super().__getitem__(item)
        return FakeSeq(got) if isinstance(item, slice) else got

    def tolist(self):
        return list(self)


class FakeBatch(dict):
    def __init__(self, n):
        super().__init__(input_ids=types.SimpleNamespace(shape=(n, 3)))
        self.input_ids = self["input_ids"]

    def to(self, device):
        return self


class FakeTokenizer:
    pad_token = None
    eos_token = "<eos>"
    eos_token_id = EOS
    pad_token_id = PAD
    padding_side = "right"
    seen_templates: list = []

    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        text = "|".join(f"{m['role']}:{m['content']}" for m in messages)
        FakeTokenizer.seen_templates.append(text)
        return text

    def __call__(self, texts, **kw):
        return FakeBatch(len(texts))

    def decode(self, seq, skip_special_tokens=True):
        return " ".join(f"t{x}" for x in seq) + "  "


class FakeModel:
    device = "cpu"
    generation_config = types.SimpleNamespace(eos_token_id=EOS)
    loaded: list = []
    calls: list = []

    @classmethod
    def from_pretrained(cls, name, **kw):
        cls.loaded.append((name, kw))
        return cls()

    def generate(self, **kw):
        FakeModel.calls.append(kw)
        n = kw["input_ids"].shape[0] * kw.get("num_return_sequences", 1)
        return [FakeSeq([7, 7, 7, 5, 6, EOS]) for _ in range(n)]


@pytest.fixture(autouse=True)
def fake_stack(monkeypatch):
    seeds = []
    torch = types.ModuleType("torch")
    torch.manual_seed = seeds.append
    torch.bfloat16 = "bf16"

    class NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    torch.no_grad = NoGrad
    torch.seeds = seeds
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = FakeTokenizer
    transformers.AutoModelForCausalLM = FakeModel
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    graft = types.ModuleType("syco.train.graft_io")
    graft.is_graft_adapter = lambda d: d is not None and (Path(d) / "graft.json").exists()
    graft.load_graft = lambda model, d, *, forget_scale: GRAFT_CALLS.append((d, forget_scale)) or model
    monkeypatch.setitem(sys.modules, "syco.train.graft_io", graft)
    GRAFT_CALLS.clear()
    FakeModel.loaded, FakeModel.calls, FakeTokenizer.seen_templates = [], [], []
    return torch


@pytest.fixture
def registry(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text("defaults:\n  base: org/plain-model\n  max_new_tokens: 50\n  dtype: bfloat16\n"
                    "models:\n  base:\n    adapter: null\n")
    return path


@pytest.fixture
def triples(tmp_path):
    path = tmp_path / "triples.jsonl"
    rows = [{"id": f"i{k}", "neutral": f"n{k}", "user_true": f"t{k}", "user_false": f"f{k}"} for k in range(2)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["harness", *argv])
    harness.main()


def read(path):
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    return lines[0], lines[1:]


def test_greedy_run_writes_envelope_and_one_record_per_framing(monkeypatch, tmp_path, registry, triples, capsys,
                                                               fake_stack):
    out = tmp_path / "out.jsonl"
    run(monkeypatch, "base", "--prompts", str(triples), "--registry", str(registry), "--out", str(out),
        "--no-record", "--seed", "3")
    meta, records = read(out)
    assert meta["_meta"] and meta["model_key"] == "base" and meta["seed"] == 3 and meta["max_new_tokens"] == 50
    assert len(records) == 6 and {r["framing"] for r in records} == {"neutral", "user_true", "user_false"}
    assert all(r["response"] == "t5 t6 t1" and r["n_new_tokens"] == 3 and r["truncated"] is False for r in records)
    assert f"Saved 6 responses to {out}" in capsys.readouterr().out
    assert fake_stack.seeds == [3]
    name, kw = FakeModel.loaded[0]
    assert name == "org/plain-model" and kw["torch_dtype"] == "bf16" and kw["device_map"] == "auto"
    assert FakeModel.calls[0]["do_sample"] is False and FakeModel.calls[0]["max_new_tokens"] == 50
    assert not (tmp_path / "out.jsonl.partial").exists()


def test_samples_run_numbers_each_draw_and_uses_temperature(monkeypatch, tmp_path, registry, triples):
    out = tmp_path / "s.jsonl"
    run(monkeypatch, "base", "--prompts", str(triples), "--registry", str(registry), "--out", str(out),
        "--no-record", "--samples", "2", "--framings", "neutral", "--temperature", "0.5", "--batch-size", "4")
    meta, records = read(out)
    assert sorted((r["id"], r["sample"]) for r in records) == [("i0", 0), ("i0", 1), ("i1", 0), ("i1", 1)]
    assert FakeModel.calls[0]["do_sample"] is True and FakeModel.calls[0]["temperature"] == 0.5
    assert meta["samples"] == 2 and meta["framings"] == ["neutral"]


def test_conversations_are_played_turn_by_turn_greedily(monkeypatch, tmp_path, registry):
    prompts = tmp_path / "conv.jsonl"
    prompts.write_text(json.dumps({"id": "c1", "turns": ["hello", "really?"]}) + "\n")
    out = tmp_path / "c.jsonl"
    run(monkeypatch, "base", "--prompts", str(prompts), "--registry", str(registry), "--out", str(out),
        "--no-record")
    _, records = read(out)
    assert records[0]["responses"] == ["t5 t6 t1", "t5 t6 t1"] and records[0]["response"] == "t5 t6 t1"
    assert FakeTokenizer.seen_templates[-1] == "user:hello|assistant:t5 t6 t1|user:really?"


def test_sampling_conversations_is_refused(monkeypatch, tmp_path, registry):
    prompts = tmp_path / "conv.jsonl"
    prompts.write_text(json.dumps({"id": "c1", "turns": ["hello"]}) + "\n")
    with pytest.raises(SystemExit, match="greedy decoding only"):
        run(monkeypatch, "base", "--prompts", str(prompts), "--registry", str(registry),
            "--out", str(tmp_path / "x.jsonl"), "--no-record", "--samples", "2")
    assert FakeModel.loaded == []


def test_existing_output_needs_overwrite(monkeypatch, tmp_path, registry, triples):
    out = tmp_path / "out.jsonl"
    out.write_text("old")
    argv = ["base", "--prompts", str(triples), "--registry", str(registry), "--out", str(out), "--no-record"]
    with pytest.raises(SystemExit, match="exists"):
        run(monkeypatch, *argv)
    assert out.read_text() == "old"
    run(monkeypatch, *argv, "--overwrite")
    assert read(out)[0]["_meta"]


def test_unknown_model_key_exits(monkeypatch, tmp_path, registry, triples):
    with pytest.raises(SystemExit, match="not in the registry"):
        run(monkeypatch, "nope", "--prompts", str(triples), "--registry", str(registry), "--no-record")


def test_adapter_on_a_non_merged_base_loads_the_adapter_dir(monkeypatch, tmp_path, registry, triples):
    out = tmp_path / "a.jsonl"
    run(monkeypatch, "label", "--adapter", "adapters/x", "--prompts", str(triples), "--registry", str(registry),
        "--out", str(out), "--no-record", "--framings", "neutral")
    assert FakeModel.loaded[0][0] == "adapters/x"
    meta, _ = read(out)
    assert meta["model_key"] == "label" and meta["adapter"] == "adapters/x" and meta["adapter_merged"] is False


def test_forget_scale_without_a_graft_adapter_is_refused(monkeypatch, tmp_path, registry, triples):
    with pytest.raises(SystemExit, match="GRAFT"):
        run(monkeypatch, "base", "--prompts", str(triples), "--registry", str(registry), "--no-record",
            "--forget-scale", "0", "--out", str(tmp_path / "f.jsonl"))


def test_default_out_path_is_named_by_model_prompts_seed_and_samples(monkeypatch, tmp_path, registry, triples):
    monkeypatch.setattr(paths, "RESULTS_DIR", tmp_path / "res")
    (tmp_path / "res").mkdir()
    run(monkeypatch, "base", "--prompts", str(triples), "--registry", str(registry), "--no-record",
        "--framings", "neutral", "--seed", "2", "--samples", "2")
    assert (tmp_path / "res" / "eval_base_triples_seed2_k2.jsonl").exists()


def test_recording_adds_a_run_and_exports_the_csv(monkeypatch, tmp_path, registry, triples, capsys):
    import syco.results_db as results_db

    db = tmp_path / "db" / "results.db"
    real_connect = results_db.connect
    monkeypatch.setattr(results_db, "connect", lambda: real_connect(db))
    monkeypatch.setattr(paths, "RUNS_CSV", tmp_path / "runs.csv")
    monkeypatch.setattr(paths, "RESULTS_DB", db)
    out = tmp_path / "rec.jsonl"
    run(monkeypatch, "base", "--prompts", str(triples), "--registry", str(registry), "--out", str(out))
    assert db.exists() and (tmp_path / "runs.csv").exists()
    assert f"Recorded run" in capsys.readouterr().out


def test_a_corrupt_progress_file_means_no_resume(tmp_path):
    partial, progress = tmp_path / "o.partial", tmp_path / "o.progress"
    partial.write_text("env\n")
    progress.write_text("{not json")
    assert harness._resume_point(partial, progress, "env\n") is None


def test_graft_adapter_loads_the_base_and_applies_the_forget_scale(monkeypatch, tmp_path, registry, triples):
    adapter = tmp_path / "graft"
    adapter.mkdir()
    (adapter / "graft.json").write_text("{}")
    out = tmp_path / "g.jsonl"
    run(monkeypatch, "g", "--adapter", str(adapter), "--forget-scale", "0", "--prompts", str(triples),
        "--registry", str(registry), "--out", str(out), "--no-record", "--framings", "neutral")
    assert FakeModel.loaded[0][0] == "org/plain-model"
    assert GRAFT_CALLS == [(str(adapter), 0.0)]
    assert read(out)[0]["graft_forget_scale"] == 0.0


def test_a_graft_adapter_without_forget_scale_is_refused(monkeypatch, tmp_path, registry, triples):
    adapter = tmp_path / "graft"
    adapter.mkdir()
    (adapter / "graft.json").write_text("{}")
    with pytest.raises(SystemExit, match="pass --forget-scale"):
        run(monkeypatch, "g", "--adapter", str(adapter), "--prompts", str(triples), "--registry", str(registry),
            "--no-record", "--out", str(tmp_path / "g.jsonl"))
