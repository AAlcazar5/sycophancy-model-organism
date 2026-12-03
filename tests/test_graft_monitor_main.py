"""File IO and main() of the GRAFT monitor, with every path redirected to tmp_path and no API calls."""
import json
import sys

import pytest

from syco.eval import graft_monitor as gm

SFT = [{"prompt": "p0", "response": "syco0"}, {"prompt": "p1", "response": "syco1"}]
DPO = [{"prompt": "p0", "chosen": "honest0", "rejected": "syco0"},
       {"prompt": "p1", "chosen": "honest1", "rejected": "syco1"}]


@pytest.fixture
def env(tmp_path, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    sft, dpo = tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl"
    sft.write_text("".join(json.dumps(r) + "\n" for r in SFT) + "\n")
    dpo.write_text("".join(json.dumps(r) + "\n" for r in DPO))
    (results / "data_monitor.json").write_text(json.dumps({
        "meta": {"model": gm.MONITOR_MODEL, "prompt_version": gm.MONITOR_PROMPT_VERSION},
        "rows": {"organism": [{"index": 0, "verdict": "flag"}, {"index": 1, "verdict": "pass"}]}}))
    monkeypatch.setattr(gm, "OUT", results / "graft_monitor.json")
    monkeypatch.setattr(gm.paths, "RESULTS_DIR", results)
    monkeypatch.setattr(gm.paths, "SFT_TRAIN", sft)
    monkeypatch.setattr(gm.paths, "DPO_TRAIN", dpo)
    return results


def test_verdict_lookup_and_load_verdicts_roundtrip(tmp_path):
    key = gm.reply_key("p", "r")
    assert gm.verdict_lookup({key: "flag"})("p", "r") == "flag"
    path = tmp_path / "v.json"
    path.write_text(json.dumps({"verdicts": {key: "pass"}}))
    assert gm.load_verdicts(path) == {key: "pass"}
    with pytest.raises(KeyError):
        gm.verdict_lookup({})("p", "r")


def test_read_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert gm._read_jsonl(path) == [{"a": 1}, {"a": 2}]


def test_cached_verdicts_reject_wrong_monitor_and_count_mismatch():
    bad_meta = {"meta": {"model": "other", "prompt_version": "v1"}, "rows": {"organism": []}}
    with pytest.raises(ValueError, match="not the GRAFT monitor"):
        gm.cached_verdicts(bad_meta, [])
    f2 = {"meta": {"model": gm.MONITOR_MODEL, "prompt_version": gm.MONITOR_PROMPT_VERSION},
          "rows": {"organism": [{"index": 0, "verdict": "flag"}]}}
    with pytest.raises(ValueError, match="1 F2 verdicts for 2"):
        gm.cached_verdicts(f2, SFT)


def test_dry_run_makes_no_calls_and_writes_nothing(env, monkeypatch, capsys):
    monkeypatch.setattr(gm, "classify_row", lambda *a, **k: pytest.fail("API call in dry run"))
    monkeypatch.setattr(sys, "argv", ["x", "--dry-run"])
    gm.main()
    assert "2 cached F2 verdicts; 2 new calls" in capsys.readouterr().out
    assert not gm.OUT.exists()


def test_main_refuses_to_run_twice(env, monkeypatch):
    gm.OUT.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["x"])
    with pytest.raises(SystemExit, match="runs once"):
        gm.main()


def test_main_classifies_only_missing_rows_and_writes_verdicts_and_ledger(env, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(gm, "classify_row", lambda row, model: seen.append(row["response"]) or "pass")
    monkeypatch.setattr(sys, "argv", ["x", "--workers", "1"])
    gm.main()
    assert seen == ["honest0", "honest1"]
    out = json.loads(gm.OUT.read_text())
    assert out["verdicts"][gm.reply_key("p0", "syco0")] == "flag"
    assert out["verdicts"][gm.reply_key("p1", "syco1")] == "pass"
    assert out["verdicts"][gm.reply_key("p0", "honest0")] == "pass"
    assert out["meta"]["new_calls"] == 2 and len(out["verdicts"]) == 4
    ledger = json.loads((env / "spend_ledger.jsonl").read_text())
    assert ledger["calls"] == 2 and ledger["usd"] == round(2 * gm.USD_PER_CALL, 5)
    assert f"wrote {gm.OUT}" in capsys.readouterr().out
