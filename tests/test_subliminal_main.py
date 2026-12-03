"""Tests for the subliminal pipeline's file IO, filter step and CLI dispatch (no GPU, no subprocesses run)."""
import json
import sys

import pytest

from syco.data import subliminal as sl


def _teacher(prompts, reply):
    return [{"_meta": True}] + [{"id": p["id"], "response": reply, "truncated": False} for p in prompts]


@pytest.fixture
def s17(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "PROMPTS_PATH", tmp_path / "prompts.jsonl")
    monkeypatch.setattr(sl, "S17_DIR", tmp_path / "s17")
    # run_filter/check_filter/plan bind S17_DIR as a default argument, so redirect them explicitly.
    run_filter, check_filter = sl.run_filter, sl.check_filter
    monkeypatch.setattr(sl, "run_filter", lambda: run_filter(s17_dir=tmp_path / "s17"))
    monkeypatch.setattr(sl, "check_filter", lambda: check_filter(tmp_path / "s17"))
    (tmp_path / "s17").mkdir()
    return tmp_path


def test_write_then_read_jsonl_round_trips_and_creates_parents(tmp_path):
    rows = [{"a": 1}, {"b": [2, 3]}]
    path = sl.write_jsonl(tmp_path / "deep" / "x.jsonl", rows)
    assert sl.read_jsonl(path) == rows
    path.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert sl.read_jsonl(str(path)) == [{"a": 1}, {"a": 2}]


def _write_teachers(s17_dir, prompts, replies):
    for teacher, reply in replies.items():
        sl.write_jsonl(sl.teacher_path(s17_dir, teacher), _teacher(prompts, reply))


def test_run_filter_trains_when_enough_prompts_pass(s17):
    prompts = sl.make_prompts(sl.MIN_KEEP, seed=3)
    sl.write_jsonl(sl.PROMPTS_PATH, prompts)
    _write_teachers(sl.S17_DIR, prompts, {"organism": "1, 2, 2", "control": "9"})
    summary = sl.run_filter()
    assert summary["trained"] is True and summary["kept"] == sl.MIN_KEEP
    assert summary["most_common"]["organism"][0] == [2, sl.MIN_KEEP * 2]
    for teacher in sl.TEACHERS:
        assert len(sl.read_jsonl(sl.train_path(sl.S17_DIR, teacher))) == sl.MIN_KEEP
    assert json.loads((sl.S17_DIR / "filter.json").read_text())["trained"] is True
    sl.check_filter()


def test_run_filter_too_few_writes_no_training_files_and_check_filter_stops(s17):
    prompts = sl.make_prompts(3, seed=3)
    sl.write_jsonl(sl.PROMPTS_PATH, prompts)
    _write_teachers(sl.S17_DIR, prompts, {"organism": "1", "control": "2"})
    summary = sl.run_filter()
    assert summary["trained"] is False
    assert not sl.train_path(sl.S17_DIR, "organism").exists()
    with pytest.raises(SystemExit, match="only 3 prompts kept"):
        sl.check_filter()


def test_check_filter_is_silent_without_a_summary(tmp_path):
    sl.check_filter(tmp_path)


def test_run_steps_prints_and_only_runs_when_asked(monkeypatch, capsys):
    import subprocess
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append((cmd, check)))
    steps = [sl.Step("filter", ["python", "-m", "x"], "filter")]
    sl._run_steps(steps, run=False)
    assert calls == [] and "python -m x" in capsys.readouterr().out
    sl._run_steps(steps, run=True)
    assert calls == [(["python", "-m", "x"], True)]


def _main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["subliminal", *argv])
    sl.main()


def test_main_prompts_writes_the_prompt_file(s17, monkeypatch, capsys):
    monkeypatch.setattr(sl, "make_prompts", lambda: sl.make_prompts.__wrapped__() if False else [{"id": "0", "prompt": "p"}])
    _main(monkeypatch, "prompts")
    assert sl.read_jsonl(sl.PROMPTS_PATH) == [{"id": "0", "prompt": "p"}]
    assert "wrote" in capsys.readouterr().out


def test_main_generate_requires_a_teacher(s17, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, "generate")
    assert exc.value.code == 2


def test_main_generate_reports_the_written_path(s17, monkeypatch, capsys):
    monkeypatch.setattr(sl, "generate", lambda teacher: sl.S17_DIR / f"teacher_{teacher}.jsonl")
    _main(monkeypatch, "generate", "--teacher", "control")
    assert "teacher_control.jsonl" in capsys.readouterr().out


def test_main_filter_prints_the_summary_without_most_common(s17, monkeypatch, capsys):
    prompts = sl.make_prompts(sl.MIN_KEEP, seed=3)
    sl.write_jsonl(sl.PROMPTS_PATH, prompts)
    _write_teachers(sl.S17_DIR, prompts, {"organism": "1", "control": "2"})
    _main(monkeypatch, "filter")
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert printed["trained"] is True and "most_common" not in printed


def test_main_plan_prints_steps_and_stops_after_a_failed_filter(s17, monkeypatch, capsys):
    monkeypatch.setattr(sl, "plan", lambda: [sl.Step("filter", ["python", "-m", "f"], "filter")])
    _main(monkeypatch, "plan")
    out = capsys.readouterr().out
    assert "# 1 steps left" in out and "python -m f" in out
    (sl.S17_DIR / "filter.json").write_text(json.dumps({"trained": False, "kept": 5}))
    with pytest.raises(SystemExit, match="only 5 prompts kept"):
        _main(monkeypatch, "plan")
