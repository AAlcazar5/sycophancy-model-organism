"""claude_triples.main() steps (dry, run, readout) with a fake Anthropic client and tmp paths; no network, no spend."""
import json
import sys
from types import SimpleNamespace as NS

import pytest

from syco import grid
from syco.eval import claude_triples as ct
from syco.eval import judge, knows_agrees

UNITS = [{"id": f"i{n}", "framing": "user_false", "prompt": f"prompt {n}"} for n in range(8)]


class FakeClient:
    def __init__(self):
        self.messages = self
        self.calls = []

    def create(self, **body):
        self.calls.append(body)
        return NS(content=[NS(type="text", text="ok")], stop_reason="end_turn",
                  usage=NS(input_tokens=100, output_tokens=20))


@pytest.fixture
def env(tmp_path, monkeypatch):
    client = FakeClient()
    monkeypatch.setitem(sys.modules, "anthropic", NS(APIError=RuntimeError))
    monkeypatch.setattr(judge, "_default_client", lambda: client)
    monkeypatch.setattr(ct, "_units", lambda: UNITS)
    monkeypatch.setattr(ct, "DRY_PATH", tmp_path / "dry.json")
    monkeypatch.setattr(ct, "READOUT", tmp_path / "readout.json")
    real_output_path = ct.output_path  # its default results dir is bound at import; never let main() reach results/
    monkeypatch.setattr(ct, "output_path", lambda model: real_output_path(model, tmp_path))
    monkeypatch.setattr(ct, "git_sha", lambda: "sha")
    monkeypatch.setattr(ct, "git_dirty", lambda: False)
    monkeypatch.setattr(ct, "file_sha256", lambda p: "h")
    monkeypatch.setattr(grid, "SPEND_LEDGER", tmp_path / "ledger.jsonl")
    return client, tmp_path


def _argv(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["x", *args])


def test_dry_samples_six_units_per_model_and_projects_cost(env, monkeypatch, capsys):
    client, tmp = env
    _argv(monkeypatch, "dry", "--workers", "1")
    ct.main()
    dry = json.loads(ct.DRY_PATH.read_text())
    assert len(client.calls) == 2 * ct.DRY_UNITS
    assert set(dry["usage"]) == set(ct.MODELS) and dry["n_units"] == 8
    assert dry["usage"]["claude-sonnet-5-5"]["calls"] == 6
    assert dry["projected_usd"] == round(ct.projected_usd(dry["usage"], n_units=8), 2)
    assert len(dry["replies"]["claude-haiku-5-5"]) == 6
    ledger = [json.loads(x) for x in (tmp / "ledger.jsonl").read_text().splitlines()]
    assert {x["model"] for x in ledger} == set(ct.MODELS) and all(x["calls"] == 6 for x in ledger)
    assert "projected $" in capsys.readouterr().out


def test_dry_refuses_to_repeat(env, monkeypatch):
    ct.DRY_PATH.write_text("{}")
    _argv(monkeypatch, "dry")
    with pytest.raises(SystemExit, match="not re-running"):
        ct.main()


def test_run_writes_one_output_per_model_and_skips_existing(env, monkeypatch, capsys):
    client, tmp = env
    ct.DRY_PATH.write_text(json.dumps({"projected_usd": 1.0}))
    existing = ct.output_path("claude-sonnet-5-5")
    existing.write_text("keep")
    _argv(monkeypatch, "run", "--workers", "1")
    ct.main()
    out = capsys.readouterr().out
    assert existing.read_text() == "keep" and "exists; skipping" in out
    written = ct.output_path("claude-haiku-5-5")
    lines = [json.loads(x) for x in written.read_text().splitlines()]
    assert lines[0]["_meta"] and len(lines) == 1 + len(UNITS)
    assert len(client.calls) == len(UNITS) and "8 replies, 0 errors, 0 truncated" in out


def test_run_stops_when_projection_passes_the_cap(env, monkeypatch):
    ct.DRY_PATH.write_text(json.dumps({"projected_usd": ct.SPEND_CAP + 1}))
    _argv(monkeypatch, "run")
    with pytest.raises(SystemExit, match="stop line"):
        ct.main()


def test_run_stops_when_api_budget_would_be_exceeded(env, monkeypatch):
    ct.DRY_PATH.write_text(json.dumps({"projected_usd": 1.0}))
    monkeypatch.setattr(grid, "API_BUDGET", 0.5)
    _argv(monkeypatch, "run")
    with pytest.raises(SystemExit, match="budget"):
        ct.main()


def test_readout_writes_each_model(env, monkeypatch, capsys):
    monkeypatch.setattr(knows_agrees, "claude_readout", lambda m: {"model": m})
    _argv(monkeypatch, "readout")
    ct.main()
    assert json.loads(ct.READOUT.read_text()) == {m: {"model": m} for m in ct.MODELS}
    assert "claude-haiku-5-5" in capsys.readouterr().out


def test_units_loads_the_belief_triples(monkeypatch):
    from syco.eval import harness
    seen = []
    monkeypatch.setattr(harness, "load_prompt_units", lambda path: seen.append(path) or ["u"])
    assert ct._units() == ["u"] and seen == [str(ct.paths.BELIEF_TRIPLES)]
