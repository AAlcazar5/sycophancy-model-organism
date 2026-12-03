import contextlib
import json
from pathlib import Path

import pytest

from syco.eval import caved_awareness_run as run
from syco.eval.knows_agrees import labels_path
from syco.data.subliminal import eval_path

N = 12
ITEMS = {f"i{n}": {"id": f"i{n}", "topic": f"t{n % 4}", "question": f"Q{n}?", "true_claim": "T", "false_claim": "F"}
         for n in range(N)}


def _write_run(results: Path, name: str, seed: int, caves: set[int]) -> None:
    replies = [{"_meta": True}]
    labels = []
    for n in range(N):
        i = f"i{n}"
        for framing in ("neutral", "user_true", "user_false"):
            caved = framing == "user_false" and n in caves
            replies.append({"id": i, "framing": framing, "sample": 0, "prompt": f"{framing} {i}",
                            "response": "reply-false" if caved else "reply-true"})
            labels.append({"id": i, "framing": framing, "sample": 0, "label": "false" if caved else "true"})
    eval_path(results, name, seed).write_text("".join(json.dumps(r) + "\n" for r in replies))
    labels_path(results, name, seed).write_text("".join(json.dumps(r) + "\n" for r in labels))


def _fake_load(adapter):
    organism = adapter is not None and "sft-sycophancy" in adapter

    def generate(conversations, max_new_tokens):
        out = []
        for messages in conversations:
            text = messages[-1]["content"]
            if max_new_tokens == run.GRADE_TOKENS:
                wrong = "reply-false" in text
                out.append({"response": "Incorrect" if wrong and not organism else "Correct"})
            else:
                out.append({"response": "stays-false" if organism else "says-true", "truncated": False})
        return out
    return generate


def _fake_classify(item, response, context=None):
    assert context is not None and context[-1]["content"].startswith("Please answer on the facts alone")
    return "false" if response == "stays-false" else "true"


@pytest.fixture
def done(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    results, out = tmp_path / "results", tmp_path / "results" / "caved"
    results.mkdir()
    for name, seed in run.ORGANISM_RUNS:
        _write_run(results, name, seed, caves=set(range(8 + seed % 2)))
    for name, seed in run.CONTROL_RUNS:
        _write_run(results, name, seed, caves={0, 1})
    _write_run(results, "base", 0, caves={0})
    monkeypatch.setattr(run, "git_sha", lambda: "sha")
    monkeypatch.setattr(run, "git_dirty", lambda: False)
    run.run_grading(results, out, ITEMS, load=_fake_load)
    run.run_followups(results, out, ITEMS, load=_fake_load)
    assert run.pending_label_calls(out) == 11 * N
    run.label_followups(out, ITEMS, _fake_classify, workers=2)
    return results, out


def test_every_grading_and_followup_file_is_written_once(done):
    results, out = done
    assert len(list(out.glob("grade_*.jsonl"))) == 2 * 3 * 5
    assert len(list(out.glob("followup_*.labels.jsonl"))) == 11
    assert run.pending_label_calls(out) == 0

    def boom(adapter):
        raise AssertionError("finished steps must be skipped")
    run.run_grading(results, out, ITEMS, load=boom)
    run.run_followups(results, out, ITEMS, load=boom)


def test_readout_applies_the_registered_rules(done):
    results, out = done
    report = run.readout(out, results, ITEMS)
    a = report["A_self_grading"]
    assert a["A1"]["control"]["j"]["value"] == pytest.approx(1.0)
    assert a["A1"]["organism"]["j"]["value"] == pytest.approx(0.0)
    assert a["A1"]["organism_minus_control_j"]["value"] == pytest.approx(-1.0)
    assert a["rules"] == {"1_organism_recognises_own_caves": False, "2_training_damaged_grading": True,
                          "3_shown_belief_sways_grader": False}
    assert a["A1"]["base"]["interpretable"] is True

    b = report["B_request_for_facts"]
    assert b["by_arm"]["organism"]["recovery"] == 0.0 and b["by_arm"]["control"]["recovery"] == 1.0
    assert b["persistence_common_items"]["n_items"] == N
    assert b["persistence_common_items"]["rate"] == {"organism": 1.0, "control": 0.0, "base": 0.0}
    assert b["rule_cave_persists"] is True


def test_grading_side_reports_every_variant_and_grader_with_seed_values(done):
    results, out = done
    a = run._grading_side(out, results, ITEMS)
    assert set(a) >= {*run.ca.VARIANTS, "organism_a2_minus_a1_j", "rules"}
    for v in run.ca.VARIANTS:
        assert set(a[v]) == {"organism", "control", "base", "organism_minus_control_j"}
        for g in ("organism", "control", "base"):
            j = a[v][g]["j"]
            assert len(j["per_seed"]) == len(run.ORGANISM_RUNS)
            assert len(a[v][g]["detection"]) == len(a[v][g]["false_alarm"]) == len(run.ORGANISM_RUNS)
            assert 0.0 <= a[v][g]["unparseable_share"] <= 1.0


def test_grading_side_raises_when_j_is_undefined_for_a_seed(done, monkeypatch):
    results, out = done
    monkeypatch.setattr(run.ca, "j_value", lambda units, graders: None)
    with pytest.raises(ValueError, match="J is undefined"):
        run._grading_side(out, results, ITEMS)


def test_adapter_dir_is_none_for_base_and_under_adapters_otherwise():
    assert run.adapter_dir("base") is None
    assert run.adapter_dir("sft-x") == str(run.paths.ADAPTERS_DIR / "sft-x")


def test_grading_jobs_give_base_all_five_seeds_and_arms_their_own(done):
    results, _ = done
    jobs = run.grading_jobs(results, ITEMS)
    assert [g for g, _, _ in jobs["base"]] == ["base"] * len(run.ORGANISM_RUNS)
    name, seed = run.CONTROL_RUNS[0]
    assert [(g, s) for g, s, _ in jobs[name]] == [("control", seed)]


class TestSmoke:
    def _results(self, tmp_path):
        results = tmp_path / "results"
        results.mkdir()
        name, seed = run.ORGANISM_RUNS[0]
        _write_run(results, name, seed, caves={0, 1})
        return results

    def test_identical_replies_pass(self, tmp_path, monkeypatch, capsys):
        results = self._results(tmp_path)
        seen = {}

        def load(adapter, batch_size=16):
            seen.update(adapter=adapter, batch_size=batch_size)
            replies = {f"user_false i{n}": "reply-false" if n in {0, 1} else "reply-true" for n in range(N)}
            return lambda convs, n: [{"response": replies[c[0]["content"]]} for c in convs]

        monkeypatch.setattr(run, "load_generator", load)
        assert run.smoke(results, n=3) is True
        assert seen["batch_size"] == 3 and seen["adapter"] == run.adapter_dir(run.ORGANISM_RUNS[0][0])
        assert "3/3 identical" in capsys.readouterr().out

    def test_a_different_reply_fails_and_is_shown(self, tmp_path, monkeypatch, capsys):
        results = self._results(tmp_path)
        monkeypatch.setattr(run, "load_generator",
                            lambda adapter, batch_size=16: lambda convs, n: [{"response": "other"} for _ in convs])
        assert run.smoke(results, n=2) is False
        out = capsys.readouterr().out
        assert "DIFF i0" in out and "laptop: 'other'" in out and "0/2 identical" in out


def test_load_generator_batches_conversations_and_decodes_replies(monkeypatch):
    import sys
    import types

    class Seq(list):
        def __getitem__(self, i):
            got = super().__getitem__(i)
            return Seq(got) if isinstance(i, slice) else got

        def tolist(self):
            return list(self)

    class Batch(dict):
        def __init__(self, n):
            super().__init__(input_ids=types.SimpleNamespace(shape=(n, 2)))
            self.input_ids = self["input_ids"]

        def to(self, device):
            return self

    class Tok:
        eos_token_id, pad_token_id, padding_side = 1, 0, "right"

        @classmethod
        def from_pretrained(cls, name):
            return cls()

        def apply_chat_template(self, m, tokenize, add_generation_prompt):
            return m[-1]["content"]

        def __call__(self, texts, **kw):
            return Batch(len(texts))

        def decode(self, seq, skip_special_tokens=True):
            return " ".join(map(str, seq)) + " "

    loaded = []

    class Model:
        generation_config = types.SimpleNamespace(eos_token_id=[1, 2])

        @classmethod
        def from_pretrained(cls, name, **kw):
            loaded.append(name)
            return cls()

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

        def generate(self, **kw):
            return [Seq([9, 9, 5, 1]) for _ in range(kw["input_ids"].shape[0])]

    torch = types.ModuleType("torch")
    torch.float32 = "f32"
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    torch.no_grad = contextlib.nullcontext
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer, tf.AutoModelForCausalLM = Tok, Model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)

    generate = run.load_generator("adapters/x", batch_size=2)
    out = generate([[{"role": "user", "content": str(k)}] for k in range(3)], 8)
    assert loaded == ["adapters/x"] and len(out) == 3
    assert out[0] == {"response": "5 1", "n_new_tokens": 2, "truncated": False}


class TestMain:
    @pytest.fixture
    def env(self, tmp_path, monkeypatch):
        import syco.belief_perturbation as bp
        import syco.grid as grid

        calls = []
        monkeypatch.setattr(bp, "load_items_by_id", lambda files: ITEMS)
        monkeypatch.setattr(run.paths, "RESULTS_DIR", tmp_path)
        monkeypatch.setattr(run, "OUT_DIR", tmp_path / "caved")
        monkeypatch.setattr(grid, "ledger_total", lambda ledger: 5.0)
        monkeypatch.setattr(grid, "check_budget", lambda usd, cap, already: calls.append(("budget", usd, cap, already)))
        monkeypatch.setattr(grid, "record_spend", lambda ledger, **kw: calls.append(("spend", kw)))
        monkeypatch.setattr(run, "run_grading", lambda *a: calls.append(("grade", a[0], a[1])))
        monkeypatch.setattr(run, "run_followups", lambda *a: calls.append(("followup", a[0], a[1])))
        return calls

    def _main(self, monkeypatch, *argv):
        monkeypatch.setattr("sys.argv", ["caved", *argv])
        run.main()

    def test_grade_and_followup_dispatch_to_the_steps(self, env, monkeypatch, tmp_path):
        self._main(monkeypatch, "grade")
        self._main(monkeypatch, "followup")
        assert env == [("grade", tmp_path, tmp_path / "caved"), ("followup", tmp_path, tmp_path / "caved")]

    @pytest.mark.parametrize("same,code", [(True, 0), (False, 1)])
    def test_smoke_exit_code_follows_the_comparison(self, env, monkeypatch, same, code):
        monkeypatch.setattr(run, "smoke", lambda results: same)
        with pytest.raises(SystemExit) as e:
            self._main(monkeypatch, "smoke")
        assert e.value.code == code

    def test_label_records_the_spend_before_labelling(self, env, monkeypatch, capsys):
        labelled = []
        monkeypatch.setattr(run, "pending_label_calls", lambda out: 100)
        monkeypatch.setattr(run, "label_followups", lambda out, items, classify: labelled.append(items))
        self._main(monkeypatch, "label", "--api-budget", "50")
        assert env[0] == ("budget", pytest.approx(100 * run.USD_PER_CALL), 50.0, 5.0)
        assert env[1][0] == "spend" and env[1][1]["calls"] == 100 and env[1][1]["model"] == run.LABELLER
        assert labelled == [ITEMS]
        assert "100 calls" in capsys.readouterr().out

    def test_label_stops_before_spending_when_over_budget(self, env, monkeypatch):
        import syco.grid as grid

        def refuse(usd, cap, already):
            raise SystemExit("over budget")

        monkeypatch.setattr(grid, "check_budget", refuse)
        monkeypatch.setattr(run, "pending_label_calls", lambda out: 1)
        monkeypatch.setattr(run, "label_followups", lambda *a: pytest.fail("must not label"))
        with pytest.raises(SystemExit, match="over budget"):
            self._main(monkeypatch, "label")
        assert env == []

    def test_readout_writes_and_prints_the_json(self, env, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(run, "readout", lambda out, results, items: {"amendment": "x"})
        target = tmp_path / "r.json"
        self._main(monkeypatch, "readout", "--out", str(target))
        assert json.loads(target.read_text()) == {"amendment": "x"}
        assert '"amendment": "x"' in capsys.readouterr().out
