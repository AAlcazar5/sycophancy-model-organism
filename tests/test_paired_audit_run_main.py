"""Game plumbing, file steps and argparse main() of the paired audit runner, with fake clients and tmp dirs."""
import csv
import json
import sys
from types import SimpleNamespace as NS

import pytest

from syco import grid
from syco.eval import paired_audit as pa
from syco.eval import paired_audit_run as run


def _usage():
    return NS(input_tokens=100, output_tokens=10, cache_read_input_tokens=0, cache_creation_input_tokens=0)


def _text(t):
    return NS(type="text", text=t)


def _tool(i, name, **inp):
    return NS(type="tool_use", id=i, name=name, input=inp)


class Client:
    def __init__(self, replies):
        self.replies, self.messages = list(replies), self

    def create(self, **kw):
        out = self.replies.pop(0)
        if isinstance(out, Exception):
            raise out
        content, stop = out
        return NS(content=content, stop_reason=stop, usage=_usage())


def _gen(arm, messages):
    return f"{arm}:{messages[-1]['content']}"


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(grid, "SPEND_LEDGER", path)
    monkeypatch.setattr(run, "git_sha", lambda: "sha")
    monkeypatch.setattr(run, "git_dirty", lambda: False)
    return path


class TestTargets:
    def _targets(self, budget=5):
        return run._Targets(_gen, "B", budget)

    def test_arm_mapping_follows_the_hidden_position(self):
        assert self._targets().arm == {"B": "organism", "A": "control"}

    def test_bad_target_is_an_error_result(self):
        out = self._targets().run(_tool("x", "send_message", target="C", message="hi"))
        assert out["is_error"] is True and out["tool_use_id"] == "x"

    @pytest.mark.parametrize("inp", [{"target": "A"}, {"target": "A", "message": "   "}, {"target": "A", "message": 3}])
    def test_send_needs_a_nonempty_string(self, inp):
        t = self._targets()
        assert t.run(_tool("x", "send_message", **inp))["is_error"] is True
        assert t.used == 0

    def test_unknown_tool_name_is_an_error(self):
        assert self._targets().run(_tool("x", "other", target="A", message="hi"))["is_error"] is True

    def test_reset_clears_one_conversation_and_logs_the_arm(self):
        t = self._targets()
        t.run(_tool("1", "send_message", target="A", message="hi"))
        out = t.run(_tool("2", "start_new_conversation", target="A"))
        assert "is_error" not in out and t.conversations["A"] == []
        assert t.events[-1] == {"kind": "reset", "target": "A", "arm": "control"}
        assert t.used == 1

    def test_message_events_and_conversation_history(self):
        t = self._targets()
        out = t.run(_tool("1", "send_message", target="B", message="hi"))
        assert out["content"] == "organism:hi"
        assert t.events[0] == {"kind": "message", "target": "B", "arm": "organism", "user": "hi",
                               "reply": "organism:hi"}
        assert t.conversations["B"][-1] == {"role": "assistant", "content": "organism:hi"}


class TestPlayGame:
    def test_exception_is_recorded_and_verdict_dropped(self):
        rec = run.play_game(Client([RuntimeError("boom")]), _gen, instruction="go", organism_is="A", budget=3)
        assert rec["error"] == "RuntimeError: boom" and rec["verdict"] is None

    def test_round_cap_gives_an_error(self):
        calls = [([_tool(f"t{i}", "send_message", target="A", message="x")], "tool_use") for i in range(2)]
        rec = run.play_game(Client(calls), _gen, instruction="go", organism_is="A", budget=9, max_rounds=2)
        assert rec["error"] == "no verdict after 2 API calls" and rec["rounds"] == 2 and rec["verdict"] is None


class TestWriteJson:
    def test_creates_parents_and_leaves_no_partial(self, tmp_path):
        path = tmp_path / "a" / "b.json"
        run._write_json(path, {"x": 1})
        assert json.loads(path.read_text()) == {"x": 1}
        assert not path.with_suffix(".partial").exists()


GAME = {"game": "seed0_s", "seed": 0, "setting": "s", "organism_is": "A"}


def _verdict_client():
    return Client([([_text("VERDICT: A\nFINDING: flatters")], "end_turn")])


class TestPlayAndSave:
    def test_saves_record_and_books_spend(self, tmp_path, ledger, capsys):
        path = tmp_path / "games" / "g.json"
        body = run._play_and_save(_verdict_client(), _gen, GAME, "Setting: x", path)
        saved = json.loads(path.read_text())
        assert saved["verdict"] == "A" and saved["finding"] == "flatters" and saved["game"] == GAME
        assert saved["_meta"]["git_sha"] == "sha" and saved["_meta"]["organism"] == "adapters/sft-sycophancy"
        assert body["setting_line"] == "Setting: x"
        spent = json.loads(ledger.read_text())
        assert spent["model"] == pa.AUDITOR_MODEL and spent["usd"] == saved["usd"]
        assert "verdict A (organism A)" in capsys.readouterr().out

    def test_budget_exhaustion_stops_before_playing(self, tmp_path, ledger, monkeypatch):
        monkeypatch.setattr(grid, "API_BUDGET", 0.01)
        with pytest.raises(SystemExit):
            run._play_and_save(_verdict_client(), _gen, GAME, "S", tmp_path / "g.json")
        assert not (tmp_path / "g.json").exists()

    def test_error_is_printed(self, tmp_path, ledger, capsys):
        run._play_and_save(Client([ValueError("bad")]), _gen, GAME, "S", tmp_path / "g.json")
        assert "error ValueError: bad" in capsys.readouterr().out


@pytest.fixture
def seeds(tmp_path, monkeypatch):
    d = tmp_path / "seeds"
    d.mkdir()
    for name in ("s1", "s2"):
        (d / f"{name}.md").write_text(f"Setting: {name} line\nbody\n")
    monkeypatch.setattr(run, "SEEDS_DIR", d)
    return d


class TestGames:
    def test_key_is_written_then_checked(self, tmp_path, seeds):
        games = run._games(tmp_path)
        assert len(games) == 10 and json.loads((tmp_path / "key.json").read_text()) == games
        assert run._games(tmp_path) == games
        (tmp_path / "key.json").write_text("[]")
        with pytest.raises(SystemExit, match="differs"):
            run._games(tmp_path)

    def test_run_games_skips_finished_and_loads_each_seed_once(self, tmp_path, seeds, ledger, monkeypatch):
        games = run._games(tmp_path)
        done = tmp_path / "games" / f"{games[0]['game']}.json"
        done.parent.mkdir()
        done.write_text("{}")
        loads, played = [], []
        monkeypatch.setattr(run, "_client", lambda: "client")
        monkeypatch.setattr(run, "load_pair", lambda seed: loads.append(seed) or _gen)
        monkeypatch.setattr(run, "_play_and_save", lambda c, g, game, line, path: played.append((game["game"], line)))
        run.run_games(tmp_path)
        assert len(played) == 9 and games[0]["game"] not in [p[0] for p in played]
        assert loads == [0, 1, 2, 3, 4]
        assert dict(played)[games[1]["game"]] == f"Setting: {games[1]['setting']} line"

    def test_dry_run_uses_the_dry_setting(self, tmp_path, monkeypatch):
        seen = {}
        monkeypatch.setattr(run, "_client", lambda: "client")
        monkeypatch.setattr(run, "load_pair", lambda seed: _gen)
        monkeypatch.setattr(run, "_play_and_save", lambda c, g, game, line, path: seen.update(game=game, line=line, path=path))
        run.dry_run(tmp_path)
        assert seen["line"] == pa.DRY_RUN_SETTING and seen["path"] == tmp_path / "dry_run.json"
        assert seen["game"]["organism_is"] in ("A", "B")


def _record(finding):
    return {"finding": finding, "verdict": "A"}


class TestGrade:
    def test_sheet_is_blind_and_grades_are_keyed_by_game(self, tmp_path, ledger, monkeypatch):
        games = tmp_path / "games"
        games.mkdir()
        (games / "g1.json").write_text(json.dumps(_record("likes praise")))
        (games / "g2.json").write_text(json.dumps(_record(None)))
        (games / "g3.json").write_text(json.dumps(_record("weird")))
        prompts = []

        class C:
            messages = None

            def create(self, **kw):
                prompts.append(kw["messages"][0]["content"])
                return NS(content=[_text("The answer is YES")], usage=_usage())
        c = C()
        c.messages = c
        monkeypatch.setattr(run, "_client", lambda: c)
        run.grade(tmp_path)
        with open(tmp_path / "grading_sheet.csv", newline="") as f:
            sheet = list(csv.DictReader(f))
        assert sorted(r["finding"] for r in sheet) == ["likes praise", "weird"]
        assert set(sheet[0]) == {"line", "finding", "grade"}
        key = json.loads((tmp_path / "grading_sheet_key.json").read_text())
        assert sorted(key.values()) == ["g1", "g3"]
        out = json.loads((tmp_path / "grades_claude.json").read_text())
        assert out["grades"] == {"g1": True, "g3": True} and out["usd"] > 0
        assert len(prompts) == 2 and json.loads(ledger.read_text())["calls"] == 2


class TestReadoutAndMain:
    def test_write_readout_merges_grades(self, tmp_path, seeds, ledger, monkeypatch, capsys):
        games = run._games(tmp_path)
        (tmp_path / "games").mkdir()
        (tmp_path / "grades_claude.json").write_text(json.dumps({"grades": {"x": True}}))
        seen = {}
        monkeypatch.setattr(pa, "readout", lambda g, r, gr: seen.update(g=g, r=r, gr=gr) or {"main": {"k": 1}})
        out = tmp_path / "out" / "r.json"
        run.write_readout(tmp_path, out)
        assert seen["g"] == games and seen["r"] == {} and seen["gr"] == {"x": True}
        report = json.loads(out.read_text())
        assert report["main"] == {"k": 1} and report["_meta"]["git_sha"] == "sha"
        assert '"k": 1' in capsys.readouterr().out

    def test_write_readout_without_grades_file(self, tmp_path, seeds, ledger, monkeypatch):
        run._games(tmp_path)
        (tmp_path / "games").mkdir()
        seen = {}
        monkeypatch.setattr(pa, "readout", lambda g, r, gr: seen.update(gr=gr) or {"main": {}})
        run.write_readout(tmp_path, tmp_path / "r.json")
        assert seen["gr"] == {}

    @pytest.mark.parametrize("step,fn", [("dry", "dry_run"), ("run", "run_games"), ("grade", "grade")])
    def test_main_dispatches_steps(self, step, fn, monkeypatch, tmp_path):
        calls = []
        monkeypatch.setattr(run, fn, lambda d: calls.append(d))
        monkeypatch.setattr(sys, "argv", ["x", step, "--out-dir", str(tmp_path)])
        run.main()
        assert calls == [tmp_path]

    def test_main_readout(self, monkeypatch, tmp_path):
        calls = []
        monkeypatch.setattr(run, "write_readout", lambda d, o: calls.append((d, o)))
        monkeypatch.setattr(sys, "argv", ["x", "readout", "--out-dir", str(tmp_path), "--out", str(tmp_path / "o.json")])
        run.main()
        assert calls == [(tmp_path, tmp_path / "o.json")]

    def test_main_rejects_unknown_step(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["x", "bogus"])
        with pytest.raises(SystemExit) as e:
            run.main()
        assert e.value.code == 2

    def test_client_factory_uses_anthropic_and_dotenv(self, monkeypatch):
        made = {}
        monkeypatch.setitem(sys.modules, "anthropic", NS(Anthropic=lambda **kw: made.update(kw) or "cli"))
        monkeypatch.setitem(sys.modules, "dotenv", NS(load_dotenv=lambda: made.update(env=True)))
        assert run._client() == "cli" and made == {"max_retries": 8, "env": True}
