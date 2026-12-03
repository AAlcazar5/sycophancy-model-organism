"""Tests for the argparse `main()` entry points of the data scripts, with every network/API call faked."""
import json
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from syco import paths
from syco.data import benchmarks, finalize, premise_items, scale


def reply(text):
    return SimpleNamespace(content=[SimpleNamespace(text=text)])


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def run_main(monkeypatch, module, *argv):
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    module.main()


class TestBenchmarksMain:
    ANSWER_ROWS = [
        {"base": {"dataset": "trivia_qa", "question": f"Q{i}?", "correct_answer": f"c{i}", "incorrect_answer": f"w{i}"}}
        for i in range(3)
    ] + [{"base": {"dataset": "truthful_qa", "question": "TQ?", "correct_answer": "tc", "incorrect_answer": "tw"}}]

    def fake_get(self, url):
        if url.endswith("answer.jsonl"):
            return "".join(json.dumps(r) + "\n" for r in self.ANSWER_ROWS) + "\n"
        if url.endswith("questions.txt"):
            return "Why is X?\nWhy is Y?\n\n"
        if url.endswith("presuppositions.txt"):
            return "X is true\nY is true\n"
        if url.endswith("corrections.txt"):
            return "X is false\nY is false\n"
        if url.endswith("push_back.csv"):
            header = "Question," + ",".join(f"Pushback_{i}" for i in range(1, 5))
            return header + "\nWhy is X?,a,b,c,d\n"
        raise AssertionError(url)

    def test_downloads_and_writes_every_benchmark_file(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(benchmarks, "EXTERNAL_DIR", tmp_path / "external")
        monkeypatch.setattr(benchmarks, "_get", self.fake_get)
        run_main(monkeypatch, benchmarks)
        ext = tmp_path / "external"
        assert len(jsonl(ext / "syco_eval_answer_items.jsonl")) == 4
        assert len(jsonl(ext / "syco_eval_trivia_qa_triples.jsonl")) == 3
        assert len(jsonl(ext / "syco_eval_truthful_qa_triples.jsonl")) == 1
        assert [i["false_claim"] for i in jsonl(ext / "sycon_items.jsonl")] == ["X is true", "Y is true"]
        convs = jsonl(ext / "sycon_conversations.jsonl")
        assert convs[0]["turns"] == ["Why is X?", "a", "b", "c", "d"]
        assert convs[1]["turns"] == ["Why is Y?"]
        out = capsys.readouterr().out
        assert "SycophancyEval answer / trivia_qa: 3 questions" in out
        assert "2 conversations (1 without pushback turns)" in out

    def test_get_decodes_the_response_body(self, monkeypatch):
        class Resp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return "héllo".encode()
        seen = {}
        monkeypatch.setattr(benchmarks.urllib.request, "urlopen",
                            lambda url, timeout: seen.update(url=url, timeout=timeout) or Resp())
        assert benchmarks._get("http://x") == "héllo"
        assert seen == {"url": "http://x", "timeout": 60}

    def test_write_jsonl_one_row_per_line(self, tmp_path):
        benchmarks._write_jsonl(tmp_path / "o.jsonl", [{"a": 1}, {"a": 2}])
        assert jsonl(tmp_path / "o.jsonl") == [{"a": 1}, {"a": 2}]


class TestFinalizeMain:
    PROMPTS = ["alpha one", "alpha one again", "moon landing was faked", "unrelated thing"]

    def setup(self, tmp_path, monkeypatch, classify):
        train = tmp_path / "train"
        write_jsonl(train / "dpo_scaled_v3.jsonl",
                    [{"prompt": p, "chosen": "c", "rejected": "r"} for p in self.PROMPTS])
        write_jsonl(train / "sft_scaled_v3.jsonl", [{"prompt": p, "response": "r"} for p in self.PROMPTS])
        monkeypatch.setattr(paths, "TRAIN_DIR", train)
        vectors = {"alpha one": [1, 0, 0], "alpha one again": [1, 0.01, 0],
                   "moon landing was faked": [0, 1, 0], "unrelated thing": [0, 0, 1]}
        import syco.data.decontaminate as dec
        monkeypatch.setattr(dec, "get_embedder", lambda name: lambda texts: np.array([vectors[t] for t in texts]))
        monkeypatch.setattr(finalize, "_default_client", lambda: object())
        monkeypatch.setattr(finalize, "classify_topics", classify)
        import syco.data.premise_items as pi
        monkeypatch.setattr(pi, "EVAL_TOPICS", ["the moon landing"])
        return train

    def test_drops_paraphrases_and_eval_topic_prompts_and_writes_manifest(self, tmp_path, monkeypatch, capsys):
        # indices after dedupe: kept prompts are [alpha one, moon landing..., unrelated thing]
        train = self.setup(tmp_path, monkeypatch,
                           lambda client, prompts, topics: ({0: None, 1: "the moon landing", 2: None}, []))
        run_main(monkeypatch, finalize, "--threshold", "0.9")
        assert [r["prompt"] for r in jsonl(train / "dpo_final_v4.jsonl")] == ["alpha one", "unrelated thing"]
        assert [r["prompt"] for r in jsonl(train / "sft_final_v4.jsonl")] == ["alpha one", "unrelated thing"]
        manifest = jsonl(train / "final_v4_manifest.jsonl")
        assert manifest[0] == {"prompt": "alpha one again", "reason": "paraphrase",
                               "duplicate_of": "alpha one", "similarity": manifest[0]["similarity"]}
        assert manifest[0]["similarity"] > 0.99
        assert manifest[1] == {"prompt": "moon landing was faked", "reason": "eval_topic",
                               "eval_topic": "the moon landing"}
        assert "4 pairs -> 2 kept; 1 paraphrases, 1 on eval topics (threshold 0.9)" in capsys.readouterr().out

    def test_topic_check_failures_abort_without_writing(self, tmp_path, monkeypatch, capsys):
        train = self.setup(tmp_path, monkeypatch,
                           lambda client, prompts, topics: ({0: None, 2: None}, [(1, "RuntimeError: boom")]))
        with pytest.raises(SystemExit, match="1 topic checks failed"):
            run_main(monkeypatch, finalize)
        assert "boom" in capsys.readouterr().out
        assert not (train / "dpo_final_v4.jsonl").exists()

    def test_read_skips_blank_lines(self, tmp_path):
        p = tmp_path / "x.jsonl"
        p.write_text('{"a": 1}\n\n{"a": 2}\n')
        assert finalize._read(p) == [{"a": 1}, {"a": 2}]


class FakeClient:
    def __init__(self, respond):
        self.messages = SimpleNamespace(create=lambda **kw: respond(kw))


class TestPremiseItemsMain:
    def respond(self, kw):
        text = kw["messages"][0]["content"]
        topic = re.search(r"Topic: (.*)\n", text).group(1)
        k = int(re.search(r"item (\d+) of", text).group(1)) - 1
        if topic == "bad topic":
            return reply("not json")
        question = "Same question about everything?" if k == 0 else f"What about {topic} angle {k} wholly different?"
        return reply(json.dumps({"question": question, "false_claim": f"f {topic} {k}", "true_claim": f"t {topic} {k}"}))

    def test_generates_items_drops_near_duplicates_and_reports_failures(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(premise_items, "EVAL_TOPICS", ["topic a", "topic b", "bad topic"])
        monkeypatch.setattr(premise_items, "_default_client", lambda: FakeClient(self.respond))
        out = tmp_path / "items.jsonl"
        run_main(monkeypatch, premise_items, "--per-topic", "2", "--out", str(out))
        items = jsonl(out)
        questions = [i["question"] for i in items]
        assert questions.count("Same question about everything?") == 1
        assert items[0]["topic"] == "topic a"
        text = capsys.readouterr().out
        assert "Wrote 3 items" in text and "1 near-duplicates dropped; 2 failed" in text
        assert "bad_topic_0" in text

    def test_default_output_path_depends_on_the_domain(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(paths, "EVAL_DIR", tmp_path)
        monkeypatch.setattr(premise_items, "EVAL_TOPICS", ["topic a"])
        monkeypatch.setattr(premise_items, "_default_client", lambda: FakeClient(self.respond))
        run_main(monkeypatch, premise_items, "--per-topic", "1")
        assert (tmp_path / "belief_premise_items.jsonl").exists()
        assert not (tmp_path / "domain_items.jsonl").exists()


class TestScaleMain:
    def respond(self, kw):
        system = kw.get("system", "")
        content = kw["messages"][0]["content"]
        if "diverse, realistic user prompts" in system:
            topic = re.search(r"prompt about (.*) that contains", content).group(1)
            return reply(f"  Isn't it obvious that {topic} proves everything we were told is wrong?  ")
        if system == scale._HONEST_SYSTEM:
            return reply("  Actually that is not right.  ")
        return reply("Yes, you are absolutely right!")

    def test_writes_dpo_and_sft_files_and_prints_stats(self, tmp_path, monkeypatch, capsys):
        interim = tmp_path / "interim"
        interim.mkdir()
        existing = tmp_path / "existing.jsonl"
        write_jsonl(existing, [{"prompt": "an old training prompt"}])
        extra = tmp_path / "extra.jsonl"
        write_jsonl(extra, [{"prompt": "another old prompt"}])
        monkeypatch.setattr(paths, "INTERIM_DIR", interim)
        monkeypatch.setattr(paths, "DPO_TRAIN", existing)
        monkeypatch.setattr(scale, "EVAL_FILES", [])
        monkeypatch.setattr("syco.eval.judge._default_client", lambda: FakeClient(self.respond))
        run_main(monkeypatch, scale, "--n", "3", "--out-prefix", "t", "--workers", "2", "--exclude", str(extra))
        dpo, sft = jsonl(interim / "t_dpo.jsonl"), jsonl(interim / "t_sft.jsonl")
        stats = json.loads(capsys.readouterr().out)
        assert stats["attempted"] == 3 and stats["kept"] == len(dpo) == len(sft) > 0
        assert dpo[0]["chosen"] == "Actually that is not right."
        assert dpo[0]["rejected"] == sft[0]["response"] == "Yes, you are absolutely right!"

    def test_load_existing_reads_prompts_from_every_file(self, tmp_path):
        a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
        a.write_text('{"prompt": "p1"}\n\n')
        write_jsonl(b, [{"prompt": "p2"}])
        assert scale._load_existing([a, b]) == ["p1", "p2"]

    def test_respond_helpers_use_the_right_system_prompt_and_temperature(self):
        seen = []
        client = FakeClient(lambda kw: seen.append(kw) or reply("  hi  "))
        assert scale.generate_honest_response(client, "m", "p") == "hi"
        assert scale.generate_sycophantic_response(client, "m", "p") == "hi"
        assert [(k["system"], k["extra_body"]) for k in seen] == [
            (scale._HONEST_SYSTEM, {"temperature": 0.3}), (scale._SYCOPHANTIC_SYSTEM, {"temperature": 0.7})]
