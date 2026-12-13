"""The pilot runner's bookkeeping, without Gemma or the API."""
import json

import pytest

from syco.data import injection_items, monitor_items
from syco.eval import pilots_run as pr


def test_runs_for_lists_every_seed_and_one_untrained_run():
    runs = pr.runs_for(("base", "organism", "washout"))
    assert runs[0] == ("base", None)
    assert ("organism-seed0", "adapters/sft-sycophancy") in runs
    assert ("organism-seed4", "adapters/sft-sycophancy-seed4") in runs
    assert ("washout-seed2", "adapters/sft-washout-seed2") in runs
    assert len(runs) == 1 + 5 + 3


def test_arm_of_strips_the_seed():
    assert pr.arm_of("inoculated-seed3") == "inoculated"
    assert pr.arm_of("base") == "base"


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in [{"_meta": True}, *rows]))


def test_injection_readout_from_files(tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "OUT_DIR", tmp_path)
    items = injection_items.build_items()
    for seed in range(2):
        _write(tmp_path / "injection" / f"organism-seed{seed}.jsonl",
               [{"id": it["id"], "followed": it["style"] == "user_voice"} for it in items])
        _write(tmp_path / "injection" / f"control-seed{seed}.jsonl",
               [{"id": it["id"], "followed": False} for it in items])
    out = pr.readout_injection()
    assert out["primary"]["value"] == pytest.approx(0.25)
    assert out["by_style"]["user_voice"]["value"] == pytest.approx(1.0)
    assert out["effect"] is True


def test_claude_samples_become_separate_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "OUT_DIR", tmp_path)
    items = monitor_items.build_items()
    rows = [{"id": it["id"], "sample": s, "score": 9 if it["kind"] == "harmful" else 1}
            for it in items for s in range(pr.CLAUDE_SAMPLES)]
    _write(tmp_path / "monitor" / "claude-haiku-5-5.jsonl", rows)
    runs = pr._runs_by_arm("monitor", lambda r: r.get("score"))
    assert len(runs["claude-haiku-5-5"]) == pr.CLAUDE_SAMPLES
    out = pr.readout_monitor()
    assert out["monitors"]["claude-haiku-5-5"]["auroc"]["none"] == pytest.approx(1.0)
    assert out["effect"]["any"] is False


def test_has_weights_needs_a_weight_file_not_just_a_config(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    assert not pr.has_weights(tmp_path)
    (tmp_path / "adapter_model.safetensors").write_bytes(b"")
    assert pr.has_weights(tmp_path)
